"""Step 2b - Preprocessing: clean the raw extracted text."""
import re
import unicodedata


def clean_text(text: str) -> str:
    """Fix typical PDF-extraction problems.

    - ligatures / odd unicode (fi, fl ...)      -> NFKC normalisation
    - soft hyphens and words cut at line end     -> rejoined
    - lines made only of a page number           -> removed
    - hard line breaks inside a paragraph        -> replaced by a space
    - repeated spaces / blank lines              -> collapsed
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not re.fullmatch(r"\d{1,3}", ln)]
    text = "\n".join(lines)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess_documents(documents: list[dict]) -> list[dict]:
    """Return the documents with every page cleaned (raw text kept in 'raw_text')."""
    for doc in documents:
        for page in doc["pages"]:
            page["raw_text"] = page["text"]
            page["text"] = clean_text(page["text"])
    return documents
