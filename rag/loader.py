"""Step 1 - Loading + step 2a - parsing (text extraction with PyMuPDF)."""
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from rag import config


def load_pdf(path: Path) -> list[dict]:
    """Extract the text of every page of a PDF, paragraph by paragraph (blocks)."""
    pages = []
    with fitz.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            blocks = page.get_text("blocks", sort=True)
            text_blocks = [b[4] for b in blocks if b[6] == 0 and b[4].strip()]
            pages.append({"page": i, "text": "\n\n".join(text_blocks)})
    return pages


def load_documents(corpus_dir: Path | str | None = None) -> list[dict]:
    """Load every PDF / TXT file of the corpus folder.

    Returns a list of {"source", "path", "n_pages", "pages": [{"page", "text"}]}.
    """
    corpus_dir = Path(corpus_dir or config.CORPUS_DIR)
    documents = []
    for path in sorted(corpus_dir.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = load_pdf(path)
        elif suffix in {".txt", ".md"} and path.name.upper() != "SOURCES.MD":
            pages = [{"page": 1, "text": path.read_text(encoding="utf-8")}]
        else:
            continue
        documents.append(
            {"source": path.name, "path": str(path), "n_pages": len(pages), "pages": pages}
        )
    return documents
