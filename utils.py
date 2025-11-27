# utils.py - clean working version

import fitz  # PyMuPDF
from pathlib import Path

DATA_DIR = Path("data")
PDF_DIR = DATA_DIR / "pdfs"
TEXT_DIR = DATA_DIR / "texts"
CHROMA_DIR = DATA_DIR / "chroma_db"

def ensure_dirs():
    """Ensure project data directories exist."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

def pdf_to_text(pdf_path: str, txt_path: str = None):
    """Extract text from a PDF using PyMuPDF."""
    pdf_path = Path(pdf_path)
    if txt_path is None:
        txt_path = TEXT_DIR / (pdf_path.stem + ".txt")
    else:
        txt_path = Path(txt_path)

    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()

    txt_path.write_text(text, encoding="utf-8")
    return str(txt_path), text

def read_text_file(path: str):
    """Read text from file."""
    path = Path(path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")
