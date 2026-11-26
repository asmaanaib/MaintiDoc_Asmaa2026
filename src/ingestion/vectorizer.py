import io
from typing import List, Dict
from PIL import Image

from qdrant_client import QdrantClient
from qdrant_client.http import models
from fastembed import ImageEmbedding
from sentence_transformers import SentenceTransformer


class MaintiDocVectorizer:
    def __init__(self, collection_name: str = "maintidoc_san", host: str = "localhost", port: int = 6333):
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port)

        print("Chargement des modèles d'embedding (BGE-M3 sur CPU pour le texte, CLIP pour l'image)...")
        # BGE-M3 pour les textes et tableaux (dimension 1024)
        self.text_model = SentenceTransformer("BAAI/bge-m3", device="cpu")
        # CLIP pour les schémas et images (dimension 512)
        self.image_model = ImageEmbedding(model_name="Qdrant/clip-ViT-B-32-vision")
        self._init_collection()

    def _init_collection(self):
        """Initialise la collection Qdrant avec une architecture multi-vecteurs (texte + image) et filtrage RBAC."""
        collections = self.client.get_collections().collections
        exists = any(col.name == self.collection_name for col in collections)

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "text_vector": models.VectorParams(size=1024, distance=models.Distance.COSINE),
                    "image_vector": models.VectorParams(size=512, distance=models.Distance.COSINE),
                },
            )
            print(f"Collection Qdrant '{self.collection_name}' créée avec succès.")
        else:
            print(f"Collection Qdrant '{self.collection_name}' déjà existante.")

    def index_extracted_data(
        self,
        texts: List[Dict],
        tables: List[Dict],
        images: List[Dict],
        access_groups: List[str] = ["tech_level_1"],
    ):
        """
        Vectorise et indexe l'ensemble des textes, tableaux et images extraits du PDF
        en y attachant les métadonnées de provenance et les règles de sécurité RBAC.
        """
        points = []
        point_id = 1

        # 1. Indexation des textes et tableaux
        text_records = texts + tables
        for record in text_records:
            content_text = record.get("text", "")
            if not content_text.strip():
                continue

            # Génération de l'embedding BGE-M3 normalisé
            vector = self.text_model.encode([content_text], normalize_embeddings=True)[0].tolist()

            payload = {
                "document_id": record.get("document_id", "SAN-MAN-001"),
                "page": record.get("page"),
                "element_id": record.get("id"),
                "modality": record.get("type", "texte"),
                "access_groups": access_groups,
                "content_snippet": content_text[:1000],
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"text_vector": vector},
                    payload=payload,
                )
            )
            point_id += 1

        # 2. Indexation des images et schémas
        for record in images:
            img_bytes = record.get("bytes")
            if not img_bytes:
                continue

            try:
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                img_embeddings = list(self.image_model.embed([image]))
                img_vector = img_embeddings[0].tolist()
            except Exception as e:
                print(f"Erreur lors de l'indexation de l'image {record.get('id')}: {e}")
                continue

            payload = {
                "document_id": record.get("document_id", "SAN-MAN-001"),
                "page": record.get("page"),
                "element_id": record.get("id"),
                "modality": "image",
                "figure_id": record.get("figure_id"),
                "access_groups": access_groups,
                "image_width": record.get("width"),
                "image_height": record.get("height"),
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"image_vector": img_vector},
                    payload=payload,
                )
            )
            point_id += 1

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
            print(f"Succès : {len(points)} éléments (textes, tableaux, schémas) indexés dans Qdrant avec contrôle RBAC.")