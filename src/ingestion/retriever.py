import io
from typing import List, Dict, Optional, Union
from PIL import Image

from qdrant_client import QdrantClient
from qdrant_client.http import models
from fastembed import ImageEmbedding
from sentence_transformers import SentenceTransformer, CrossEncoder


class MaintiDocRetriever:
    def __init__(
        self,
        collection_name: str = "maintidoc_san",
        host: str = "localhost",
        port: int = 6333,
        text_model: Optional[SentenceTransformer] = None,
        image_model: Optional[ImageEmbedding] = None,
        reranker_model: Optional[CrossEncoder] = None,
        load_reranker: bool = True,
    ):
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port)

        self.text_model = text_model or SentenceTransformer("BAAI/bge-m3", device="cpu")
        self.image_model = image_model or ImageEmbedding(model_name="Qdrant/clip-ViT-B-32-vision")
        self.reranker_model = reranker_model or (
            CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu") if load_reranker else None
        )

    def _build_rbac_filter(self, access_groups: Optional[List[str]]) -> Optional[models.Filter]:
        """Construit un filtre Qdrant vérifiant qu'au moins un groupe de l'utilisateur est autorisé."""
        if not access_groups:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="access_groups",
                    match=models.MatchAny(any=access_groups),
                )
            ]
        )

    def _format_citation(self, item: Dict) -> Dict:
        """Construit une structure de citation/preuve normalisée et vérifiable."""
        return {
            "document_id": item.get("document_id") or "Manuel_Maintenance_SAN_Projet_Integrateur.pdf",
            "page": item.get("page"),
            "element_id": item.get("element_id"),
            "modality": item.get("modality"),
            "figure_id": item.get("figure_id"),
            "vector_score": round(float(item.get("score", 0.0)), 4),
            "rerank_score": (
                round(float(item["rerank_score"]), 4)
                if item.get("rerank_score") is not None
                else None
            ),
        }

    def search_text(
        self,
        query: str,
        access_groups: Optional[List[str]] = None,
        limit: int = 5,
    ) -> List[Dict]:
        """Recherche sémantique sur textes et tableaux via BGE-M3."""
        query_vector = self.text_model.encode([query], normalize_embeddings=True)[0].tolist()
        rbac_filter = self._build_rbac_filter(access_groups)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="text_vector",
            query_filter=rbac_filter,
            limit=limit,
            with_payload=True,
        )

        results = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                {
                    "id": point.id,
                    "score": float(point.score),
                    "source_channel": "text_vector",
                    "document_id": payload.get("document_id"),
                    "page": payload.get("page"),
                    "element_id": payload.get("element_id"),
                    "modality": payload.get("modality"),
                    "figure_id": payload.get("figure_id"),
                    "access_groups": payload.get("access_groups", []),
                    "content_snippet": payload.get("content_snippet", ""),
                }
            )
        return results

    def search_images(
        self,
        query: Union[bytes, Image.Image, str],
        access_groups: Optional[List[str]] = None,
        limit: int = 3,
    ) -> List[Dict]:
        """Recherche visuelle sur schémas/images via CLIP (requête image PIL ou bytes)."""
        if isinstance(query, bytes):
            img_input = Image.open(io.BytesIO(query)).convert("RGB")
        elif isinstance(query, Image.Image):
            img_input = query.convert("RGB")
        else:
            return []

        img_vector = list(self.image_model.embed([img_input]))[0].tolist()
        rbac_filter = self._build_rbac_filter(access_groups)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=img_vector,
            using="image_vector",
            query_filter=rbac_filter,
            limit=limit,
            with_payload=True,
        )

        results = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                {
                    "id": point.id,
                    "score": float(point.score),
                    "source_channel": "image_vector",
                    "document_id": payload.get("document_id"),
                    "page": payload.get("page"),
                    "element_id": payload.get("element_id"),
                    "modality": payload.get("modality", "image"),
                    "figure_id": payload.get("figure_id"),
                    "access_groups": payload.get("access_groups", []),
                    "content_snippet": (
                        f"[Schéma / Figure {payload.get('figure_id') or payload.get('element_id')} "
                        f"- Page {payload.get('page')}]"
                    ),
                }
            )
        return results

    def hybrid_search(
        self,
        query: Union[str, bytes, Image.Image],
        access_groups: Optional[List[str]] = None,
        text_limit: int = 5,
        image_limit: int = 3,
    ) -> List[Dict]:
        """Combine les résultats texte/tableaux et schémas/images sous le même filtre RBAC."""
        text_hits = (
            self.search_text(query=query, access_groups=access_groups, limit=text_limit)
            if isinstance(query, str)
            else []
        )
        image_hits = self.search_images(query=query, access_groups=access_groups, limit=image_limit)

        merged_by_id: Dict[Union[int, str], Dict] = {}
        for item in text_hits + image_hits:
            pid = item["id"]
            if pid not in merged_by_id or item["score"] > merged_by_id[pid]["score"]:
                merged_by_id[pid] = item

        return sorted(merged_by_id.values(), key=lambda x: x["score"], reverse=True)

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5,
        min_rerank_score: Optional[float] = None,
    ) -> List[Dict]:
        """Réordonne les candidats avec un Cross-Encoder multilingue et attache la citation."""
        if not candidates:
            return []

        if self.reranker_model is None:
            self.reranker_model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")

        pairs = []
        for cand in candidates:
            doc_text = (cand.get("content_snippet") or "").strip()
            if not doc_text:
                doc_text = (
                    f"Élément {cand.get('element_id')} de type {cand.get('modality')} "
                    f"en page {cand.get('page')}"
                )
            pairs.append((query, doc_text))

        scores = self.reranker_model.predict(pairs)

        reranked = []
        for cand, r_score in zip(candidates, scores):
            score_val = float(r_score)
            if min_rerank_score is not None and score_val < min_rerank_score:
                continue
            updated = dict(cand)
            updated["rerank_score"] = score_val
            updated["citation"] = self._format_citation(updated)
            reranked.append(updated)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]

    def retrieve_and_rerank(
        self,
        query: str,
        access_groups: Optional[List[str]] = None,
        initial_text_limit: int = 8,
        initial_image_limit: int = 3,
        top_k: int = 4,
        min_rerank_score: Optional[float] = None,
    ) -> List[Dict]:
        """Pipeline complet de l'Étape 2 : recherche hybride + RBAC + reranking + citations."""
        candidates = self.hybrid_search(
            query=query,
            access_groups=access_groups,
            text_limit=initial_text_limit,
            image_limit=initial_image_limit,
        )
        return self.rerank(
            query=query,
            candidates=candidates,
            top_k=top_k,
            min_rerank_score=min_rerank_score,
        )