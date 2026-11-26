import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import os
from typing import List, Dict, Any

class PDFStructureExtractor:
    def __init__(self, pdf_path: str, document_id: str, equipment_family: str, access_groups: List[str]):
        self.pdf_path = pdf_path
        self.document_id = document_id
        self.equipment_family = equipment_family
        self.access_groups = access_groups
        
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"Le fichier PDF {pdf_path} est introuvable.")
        
        self.doc = fitz.open(pdf_path)

    def extract_content(self) -> List[Dict[str, Any]]:
        """
        Extrait les blocs de texte et les éléments visuels de chaque page du PDF,
        en appliquant un OCR local si la page est un scan ou contient des schémas.
        """
        extracted_chunks = []

        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            
            # 1. Extraction du texte brut de la page
            page_text = page.get_text("text")
            
            # Gestion des cas limites (Fallback OCR si le PDF est un scan brut < 50 caractères)
            if len(page_text.strip()) < 50:
                pix = page.get_pixmap(dpi=150)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                page_text = pytesseract.image_to_string(img, lang="fra")

            # Ajouter le chunk textuel principal de la page
            if page_text.strip():
                extracted_chunks.append({
                    "content_type": "text",
                    "text": page_text.strip(),
                    "metadata": {
                        "document_id": self.document_id,
                        "page_number": page_num + 1,
                        "element_id": f"page_{page_num + 1}_text",
                        "equipment_family": self.equipment_family,
                        "access_groups": self.access_groups
                    }
                })

            # 2. Extraction des images et schémas présents sur la page
            image_list = page.get_images(full=True)
            for img_index, img_info in enumerate(image_list):
                xref = img_info[0]
                base_image = self.doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # Validation et redimensionnement préventif (Edge Case: images > 4096px)
                try:
                    image = Image.open(io.BytesIO(image_bytes))
                    if image.width > 4096 or image.height > 4096:
                        image.thumbnail((4096, 4096), Image.Resampling.BILINEAR)
                        buffered = io.BytesIO()
                        image.save(buffered, format=image_ext.upper() if image_ext != 'jpg' else 'JPEG')
                        image_bytes = buffered.getvalue()
                except Exception as e:
                    print(f"Avertissement: Impossible de traiter l'image {xref} à la page {page_num + 1}: {e}")
                    continue

                # OCR sur l'image extraite (schéma / diagramme)
                try:
                    ocr_text = pytesseract.image_to_string(Image.open(io.BytesIO(image_bytes)), lang="fra")
                except Exception:
                    ocr_text = ""

                extracted_chunks.append({
                    "content_type": "schematic",
                    "image_bytes": image_bytes,
                    "ocr_text": ocr_text.strip(),
                    "metadata": {
                        "document_id": self.document_id,
                        "page_number": page_num + 1,
                        "element_id": f"fig_{page_num + 1}_{img_index + 1}",
                        "equipment_family": self.equipment_family,
                        "access_groups": self.access_groups
                    }
                })

        return extracted_chunks