import json
from pprint import pprint
from src.ingestion.retriever import MaintiDocRetriever
from src.agent.graph import build_maintidoc_graph


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def main() -> None:
    print("Initialisation du retriever Qdrant et du graphe LangGraph MAINTiDOC...")
    retriever = MaintiDocRetriever()
    graph = build_maintidoc_graph(retriever)

    # ------------------------------------------------------------------
    # ÉTAPE 1 : Contrôle d'accès RBAC (utilisateur sans droit 'maint')
    # ------------------------------------------------------------------
    print_section("1. CONTROLE D'ACCES RBAC (ACCES REFUSE)")
    state_denied = graph.invoke({
        "question": "Quelle est la procédure pour un voyant orange sur SAN-01 ?",
        "search_query": "voyant orange SAN-01",
        "access_groups": ["guest"],
        "top_k": 3,
        "min_rerank_score": 0.3,
        "attempt": 0,
        "max_attempts": 1,
    })
    print("Groupes utilisateur :", ["guest"])
    print("Réponse système     :", state_denied.get("answer"))
    print("Citations           :", state_denied.get("citations", []))

    # ------------------------------------------------------------------
    # ÉTAPE 2 : RAG Qdrant + Reranking + Lookup MCP + Brouillon Ticket
    # ------------------------------------------------------------------
    print_section("2. RAG + LOOKUP MCP + BROUILLON TICKET (EN ATTENTE)")
    state_pending = graph.invoke({
        "question": "Voyant orange sur SAN-01, donne la procédure et prépare un ticket",
        "search_query": "voyant orange SAN-01",
        "access_groups": ["maint"],
        "top_k": 3,
        "min_rerank_score": 0.3,
        "attempt": 0,
        "max_attempts": 2,
    })

    print("Réponse RAG générée :")
    print(state_pending.get("answer"))

    print("\nCitations vérifiables :")
    pprint(state_pending.get("citations", []))

    print("\nHistorique équipement via MCP (get_equipment_history) :")
    pprint(state_pending.get("mcp_history", []))

    print("\nTickets ouverts via MCP (get_open_tickets) :")
    pprint(state_pending.get("mcp_open_tickets", []))

    print("\nBrouillon de ticket généré (statut attendu : pending_human_approval) :")
    pprint(state_pending.get("ticket_draft"))

    print("\nTicket créé avant validation humaine :", state_pending.get("created_ticket"))

    # ------------------------------------------------------------------
    # ÉTAPE 3 : Validation Humaine (Human-in-the-Loop) + Création MCP
    # ------------------------------------------------------------------
    print_section("3. VALIDATION HUMAINE + CREATION DU TICKET VIA MCP")
    choix = input("Valider la création du ticket ? (o/n) : ").strip().lower()
    state_approved = graph.invoke({
        **state_pending,
        "human_approved": choix in ("o", "oui", "y", "yes"),
    })

    print("Ticket créé après décision humaine :")
    pprint(state_approved.get("created_ticket"))


if __name__ == "__main__":
    main()