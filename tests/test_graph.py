from src.ingestion.retriever import MaintiDocRetriever
from src.agent.graph import build_maintidoc_graph


def run_graph_tests():
    retriever = MaintiDocRetriever(collection_name="maintidoc_san")
    app = build_maintidoc_graph(
        retriever=retriever,
        ollama_model="deepseek-r1:1.5b",
    )

    print("\n--- Test Graphe 1 : Requête autorisée + LLM ---")
    state_ok = app.invoke(
        {
            "question": "Quel est le workflow de maintenance et de sécurité ?",
            "search_query": "workflow maintenance sécurité circuit documentaire",
            "access_groups": ["tech_level_1"],
            "top_k": 1,
            "min_rerank_score": 0.3,
            "attempt": 0,
            "max_attempts": 2,
            "evidence": [],
            "is_sufficient": False,
            "answer": "",
            "citations": [],
        }
    )
    print(f"Tentatives effectuées : {state_ok['attempt']} | Preuves jugées suffisantes : {state_ok['is_sufficient']}")
    print(state_ok["answer"])
    print("\nCitations :", state_ok["citations"])

    print("\n--- Test Graphe 2 : Groupe non autorisé (RBAC) ---")
    state_denied = app.invoke(
        {
            "question": "Quel est le workflow de maintenance et de sécurité ?",
            "search_query": "workflow maintenance sécurité circuit documentaire",
            "access_groups": ["unauthorized_group"],
            "top_k": 3,
            "min_rerank_score": 0.3,
            "attempt": 0,
            "max_attempts": 2,
            "evidence": [],
            "is_sufficient": False,
            "answer": "",
            "citations": [],
        }
    )
    print(f"Tentatives effectuées : {state_denied['attempt']} | Nb citations : {len(state_denied['citations'])}")
    print(state_denied["answer"])


if __name__ == "__main__":
    run_graph_tests()