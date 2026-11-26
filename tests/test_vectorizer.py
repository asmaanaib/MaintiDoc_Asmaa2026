from pathlib import Path
import sys

# Ajoute le dossier racine au chemin d'importation Python
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app import parse_pdf
from src.ingestion.vectorizer import MaintiDocVectorizer

def test_pdf_parsing_and_qdrant_indexing():
    # 1. Localiser le PDF à la racine du projet
    pdf_path = Path("Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
    
    if not pdf_path.exists():
        print(f"❌ Erreur : Le fichier {pdf_path.name} est introuvable à la racine de MAINTIDOC.")
        return

    print(f"📄 Fichier PDF trouvé : {pdf_path.name}")
    pdf_bytes = pdf_path.read_bytes()

    # 2. Utiliser la fonction d'extraction PyMuPDF du prototype du professeur[cite: 7]
    print("⚙️ Extraction des textes, tableaux et schémas en cours...")
    texts, tables, images = parse_pdf(pdf_bytes, pdf_path.name)
    
    print(f"   -> Blocs textuels extraits : {len(texts)}")
    print(f"   -> Tableaux détectés : {len(tables)}")
    print(f"   -> Images / Schémas extraits : {len(images)}")

    # 3. Initialiser notre vectoriseur industriel Qdrant (Étape 1 de la roadmap)[cite: 20]
    print("\n🚀 Connexion à Qdrant et initialisation du vectoriseur...")
    vectorizer = MaintiDocVectorizer(collection_name="maintidoc_san")

    # 4. Indexer les données avec les métadonnées de sécurité RBAC
    print("🔒 Indexation hybride (BGE-M3 pour textes/tableaux, CLIP pour schémas)...")
    vectorizer.index_extracted_data(
        texts=texts,
        tables=tables,
        images=images,
        access_groups=["tech_level_1", "maintenance_admin"]
    )

    print("\n✅ Succès total ! Le stockage vectoriel est industrialisé dans Qdrant.")

if __name__ == "__main__":
    test_pdf_parsing_and_qdrant_indexing()