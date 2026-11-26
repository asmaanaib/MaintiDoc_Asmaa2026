import json
import os
from typing import TypedDict, List, Dict, Optional, Literal, Callable
from urllib import request, error

from langgraph.graph import StateGraph, START, END

from src.ingestion.retriever import MaintiDocRetriever
from src.mcp.server import (
    get_equipment_history,
    get_open_tickets,
    create_ticket,
    register_human_approval,
)


class MaintiDocState(TypedDict, total=False):
    question: str
    search_query: str
    access_groups: List[str]
    top_k: int
    min_rerank_score: float
    attempt: int
    max_attempts: int
    evidence: List[Dict]
    is_sufficient: bool
    answer: str
    citations: List[Dict]
    # Champs MCP & validation humaine (optionnels pour rétrocompatibilité)
    equipment_id: Optional[str]
    user_role: str
    mcp_history: List[Dict]
    mcp_open_tickets: List[Dict]
    ticket_draft: Optional[Dict]
    human_approved: bool
    approval_token: Optional[str]
    created_ticket: Optional[Dict]


def call_ollama_llm(
    prompt: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 120,
) -> str:
    """Appelle l'API locale d'Ollama (/api/generate) et retourne la réponse générée."""
    target_model = model or os.getenv("OLLAMA_MODEL", "deepseek-r1:8b")
    target_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    endpoint = f"{target_url}/api/generate"

    payload = {
        "model": target_model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
        },
    }

    req = request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with request.urlopen(req, timeout=timeout) as resp:
        raw_body = resp.read().decode("utf-8")
        data = json.loads(raw_body)
        return (data.get("response") or "").strip()


def _build_fallback_answer(docs: List[Dict], note: Optional[str] = None) -> str:
    lines = []
    if note:
        lines.append(f"[{note}]")
    lines.append(f"Synthèse basée sur {len(docs)} preuve(s) récupérée(s) :")
    for d in docs:
        cit = d.get("citation", {})
        extrait = " ".join((d.get("content_snippet") or "").split())[:200]
        lines.append(
            f"- ({cit.get('document_id')}, p.{cit.get('page')}, {cit.get('element_id')}, "
            f"rerank={cit.get('rerank_score')}) : {extrait}"
        )
    return "\n".join(lines)


def _infer_equipment_id(state: MaintiDocState) -> Optional[str]:
    if state.get("equipment_id"):
        return str(state["equipment_id"]).strip().upper()
    q_upper = (state.get("question") or "").upper()
    for candidate in ("SAN-01", "PUMP-02"):
        if candidate in q_upper:
            return candidate
    return None


def build_maintidoc_graph(
    retriever: MaintiDocRetriever,
    llm_callable: Optional[Callable[[str], str]] = None,
    ollama_model: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
):
    """
    Construit le graphe LangGraph de recherche documentaire + outils MCP :
    - filtrage RBAC via access_groups
    - reranking via MaintiDocRetriever.retrieve_and_rerank
    - boucle de reformulation bornée (max_attempts)
    - génération LLM ancrée sur les preuves avec citations vérifiables
    - consultation MCP (historique + tickets ouverts) et préparation brouillon ticket avec validation humaine
    """

    def retrieve_node(state: MaintiDocState) -> Dict:
        docs = retriever.retrieve_and_rerank(
            query=state["search_query"],
            access_groups=state["access_groups"],
            initial_text_limit=8,
            initial_image_limit=2,
            top_k=state["top_k"],
            min_rerank_score=None,
        )
        return {
            "evidence": docs,
            "attempt": state.get("attempt", 0) + 1,
        }

    def grade_evidence_node(state: MaintiDocState) -> Dict:
        docs = state.get("evidence", [])
        threshold = state.get("min_rerank_score", 0.0)

        if not docs:
            return {"is_sufficient": False}

        top_score = docs[0].get("rerank_score")
        sufficient = top_score is not None and float(top_score) >= threshold
        return {"is_sufficient": sufficient}

    def rewrite_query_node(state: MaintiDocState) -> Dict:
        base_q = state["question"].strip()
        expanded = f"{base_q} procédure maintenance sécurité schéma architecture SAN"
        return {"search_query": expanded}

    def generate_node(state: MaintiDocState) -> Dict:
        docs = state.get("evidence", [])
        citations = [d["citation"] for d in docs if d.get("citation")]

        if not docs:
            return {
                "answer": (
                    "Aucune preuve autorisée ou suffisamment pertinente n'a été trouvée "
                    "dans la base documentaire pour répondre à cette demande."
                ),
                "citations": [],
            }

        context_blocks = []
        for idx, d in enumerate(docs, start=1):
            cit = d.get("citation", {})
            header = (
                f"[Source {idx} | doc={cit.get('document_id')} | "
                f"page={cit.get('page')} | elem={cit.get('element_id')} | "
                f"rerank={cit.get('rerank_score')}]"
            )
            snippet = (d.get("content_snippet") or "").strip()
            context_blocks.append(f"{header}\n{snippet}")

        context_text = "\n\n".join(context_blocks)

        prompt = (
            "Tu es un assistant technique MAINTiDOC spécialisé dans la maintenance SAN.\n"
            "Règles strictes :\n"
            "1. Réponds UNIQUEMENT à partir des preuves fournies ci-dessous.\n"
            "2. Cite systématiquement chaque affirmation sous la forme (document_id, p.X, element_id).\n"
            "3. Si une information ne figure pas dans les preuves, indique-le clairement sans rien inventer.\n\n"
            f"Question : {state['question']}\n\n"
            f"Preuves :\n{context_text}\n\n"
            "Réponse concise et structurée :"
        )

        if llm_callable is not None:
            try:
                answer_text = llm_callable(prompt)
            except Exception as exc:
                answer_text = _build_fallback_answer(
                    docs, note=f"Fallback LLM callable ({type(exc).__name__})"
                )
        else:
            try:
                answer_text = call_ollama_llm(
                    prompt=prompt,
                    model=ollama_model,
                    base_url=ollama_base_url,
                )
                if not answer_text:
                    answer_text = _build_fallback_answer(
                        docs, note="Fallback : réponse LLM vide"
                    )
            except (error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                answer_text = _build_fallback_answer(
                    docs, note=f"Fallback : Ollama indisponible ({type(exc).__name__})"
                )

        return {
            "answer": answer_text,
            "citations": citations,
        }

    def mcp_lookup_node(state: MaintiDocState) -> Dict:
        eq_id = _infer_equipment_id(state)
        role = state.get("user_role", "technician")
        if not eq_id:
            return {"mcp_history": [], "mcp_open_tickets": []}

        hist_res = get_equipment_history(equipment_id=eq_id, user_role=role)
        open_res = get_open_tickets(equipment_id=eq_id, user_role=role)

        return {
            "equipment_id": eq_id,
            "mcp_history": hist_res.get("history", []) if hist_res.get("ok") else [],
            "mcp_open_tickets": open_res.get("open_tickets", []) if open_res.get("ok") else [],
        }

    def ticket_workflow_node(state: MaintiDocState) -> Dict:
        q_lower = (state.get("question") or "").lower()
        wants_ticket = "ticket" in q_lower or bool(state.get("ticket_draft")) or bool(state.get("human_approved"))
        eq_id = _infer_equipment_id(state)

        if not wants_ticket or not eq_id:
            return {}

        draft = state.get("ticket_draft") or {
            "equipment_id": eq_id,
            "title": f"Intervention maintenance - {eq_id}",
            "description": f"Demande issue de : {state.get('question', '').strip()}",
            "status": "pending_human_approval",
        }

        if not state.get("human_approved"):
            return {
                "ticket_draft": draft,
                "created_ticket": None,
            }

        token = state.get("approval_token") or register_human_approval(
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
        )
        res = create_ticket(
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
            approval_token=token,
            user_role=state.get("user_role", "technician"),
        )
        return {
            "ticket_draft": {**draft, "status": "approved"},
            "approval_token": token,
            "created_ticket": res.get("ticket") if res.get("ok") else res,
        }

    def route_after_grading(
        state: MaintiDocState,
    ) -> Literal["generate", "rewrite_query"]:
        if state.get("is_sufficient"):
            return "generate"
        if state.get("attempt", 1) >= state.get("max_attempts", 2):
            return "generate"
        return "rewrite_query"

    graph_builder = StateGraph(MaintiDocState)

    graph_builder.add_node("retrieve", retrieve_node)
    graph_builder.add_node("grade_evidence", grade_evidence_node)
    graph_builder.add_node("rewrite_query", rewrite_query_node)
    graph_builder.add_node("generate", generate_node)
    graph_builder.add_node("mcp_lookup", mcp_lookup_node)
    graph_builder.add_node("ticket_workflow", ticket_workflow_node)

    graph_builder.add_edge(START, "retrieve")
    graph_builder.add_edge("retrieve", "grade_evidence")
    graph_builder.add_conditional_edges(
        "grade_evidence",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )
    graph_builder.add_edge("rewrite_query", "retrieve")
    graph_builder.add_edge("generate", "mcp_lookup")
    graph_builder.add_edge("mcp_lookup", "ticket_workflow")
    graph_builder.add_edge("ticket_workflow", END)

    return graph_builder.compile()
