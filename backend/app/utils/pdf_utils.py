import fitz
from typing import List


def extract_text_from_pdf(path: str) -> List[str]:
    """Extracts text per page from a PDF using PyMuPDF."""
    doc = fitz.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return pages
