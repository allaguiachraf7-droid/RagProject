"""Step 3 - Chunking & metadata (LangChain RecursiveCharacterTextSplitter)."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Split page by page so every chunk keeps its (source, page) metadata.

    Returns a list of {"id", "text", "metadata": {"source", "page", "chunk_index", "chunk_id"}}.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for doc in documents:
        idx = 0
        for page in doc["pages"]:
            for piece in splitter.split_text(page["text"]):
                if len(piece.strip()) < config.MIN_CHUNK_CHARS:
                    continue
                chunk_id = f"{doc['source']}::p{page['page']}::c{idx}"
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": piece.strip(),
                        "metadata": {
                            "source": doc["source"],
                            "page": page["page"],
                            "chunk_index": idx,
                            "chunk_id": chunk_id,
                        },
                    }
                )
                idx += 1
    return chunks
