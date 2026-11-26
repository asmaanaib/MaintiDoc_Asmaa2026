from src.ingestion.retriever import MaintiDocRetriever


def run_retrieval_tests(retriever: MaintiDocRetriever):
    query = "procédure maintenance SAN schéma architecture"
    print(f"\n🔍 Requête : '{query}'")

    print("\n--- Test 1 : Accès autorisé (access_groups=['tech_level_1']) ---")
    hits = retriever.hybrid_search(
        query=query,
        access_groups=["tech_level_1"],
        text_limit=4,
        image_limit=2,
    )
    print(f"Nombre de résultats : {len(hits)}")
    for idx, hit in enumerate(hits, start=1):
        print(
            f"{idx}. [{hit['modality']}] score={hit['score']:.4f} | "
            f"page={hit['page']} | id_elem={hit['element_id']} | "
            f"extrait={hit['content_snippet'][:90]!r}"
        )

    print("\n--- Test 2 : Accès refusé / RBAC (access_groups=['unauthorized_group']) ---")
    denied_hits = retriever.hybrid_search(
        query=query,
        access_groups=["unauthorized_group"],
        text_limit=4,
        image_limit=2,
    )
    print(f"Nombre de résultats (attendu = 0) : {len(denied_hits)}")


def run_image_vector_self_test(retriever: MaintiDocRetriever):
    points, _ = retriever.client.scroll(
        collection_name="maintidoc_san",
        with_payload=True,
        with_vectors=True,
        limit=50,
    )

    target_point = None
    for p in points:
        if (p.payload or {}).get("modality") == "image":
            target_point = p
            break

    print("\n🖼️ --- Test 3 : Cohérence Vecteur Image (image_vector) + RBAC ---")
    if not target_point or not isinstance(target_point.vector, dict):
        print("Aucun point image avec vecteurs nommés trouvé.")
        return

    img_vec = target_point.vector.get("image_vector")
    if not img_vec:
        print("Clé 'image_vector' absente sur ce point.")
        return

    payload = target_point.payload or {}
    print(
        f"Requête avec le vecteur de : page={payload.get('page')}, "
        f"id_elem={payload.get('element_id')}, "
        f"dim={len(img_vec)}"
    )

    rbac_filter = retriever._build_rbac_filter(["tech_level_1"])
    res = retriever.client.query_points(
        collection_name="maintidoc_san",
        query=img_vec,
        using="image_vector",
        query_filter=rbac_filter,
        limit=3,
        with_payload=True,
    )

    for idx, item in enumerate(res.points, start=1):
        pl = item.payload or {}
        print(
            f"{idx}. [{pl.get('modality')}] score={item.score:.4f} | "
            f"page={pl.get('page')} | id_elem={pl.get('element_id')} | "
            f"fig={pl.get('figure_id')}"
        )

    denied_res = retriever.client.query_points(
        collection_name="maintidoc_san",
        query=img_vec,
        using="image_vector",
        query_filter=retriever._build_rbac_filter(["unauthorized_group"]),
        limit=3,
        with_payload=True,
    )
    print(f"Résultats image avec groupe non autorisé (attendu = 0) : {len(denied_res.points)}")


def run_rerank_test(retriever: MaintiDocRetriever):
    query = "workflow maintenance sécurité circuit documentaire"
    print(f"\n🎯 --- Test 4 : Reranking Multilingue | Requête : '{query}' ---")

    candidates = retriever.search_text(
        query=query,
        access_groups=["tech_level_1"],
        limit=6,
    )

    print("\nAvant Reranking (tri BGE-M3 cosinus) :")
    for idx, c in enumerate(candidates, start=1):
        print(
            f"{idx}. [{c['modality']}] vec_score={c['score']:.4f} | "
            f"page={c['page']} | id={c['element_id']}"
        )

    reranked = retriever.rerank(query=query, candidates=candidates, top_k=4)

    print("\nAprès Reranking (Cross-Encoder bge-reranker-v2-m3) :")
    for idx, c in enumerate(reranked, start=1):
        print(
            f"{idx}. [{c['modality']}] rerank={c['rerank_score']:.4f} "
            f"(vec={c['score']:.4f}) | page={c['page']} | id={c['element_id']} | "
            f"extrait={c['content_snippet'][:80]!r}"
        )


def run_full_pipeline_test(retriever: MaintiDocRetriever):
    query = "workflow maintenance sécurité circuit documentaire"
    print(f"\n🚀 --- Test 5 : retrieve_and_rerank complet | Requête : '{query}' ---")

    results = retriever.retrieve_and_rerank(
        query=query,
        access_groups=["tech_level_1"],
        initial_text_limit=8,
        initial_image_limit=2,
        top_k=3,
    )

    for rank, item in enumerate(results, start=1):
        cit = item["citation"]
        print(
            f"{rank}. [{cit['modality']}] rerank={cit['rerank_score']} "
            f"(vec={cit['vector_score']}) | page={cit['page']} | "
            f"id={cit['element_id']} | doc={cit['document_id']}"
        )
        print(f"   extrait : {item['content_snippet'][:100]!r}")


if __name__ == "__main__":
    shared_retriever = MaintiDocRetriever(collection_name="maintidoc_san")
    run_retrieval_tests(shared_retriever)
    run_image_vector_self_test(shared_retriever)
    run_rerank_test(shared_retriever)
    run_full_pipeline_test(shared_retriever)