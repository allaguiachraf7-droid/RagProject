"""Build the index and print the figures needed for the report (screenshots).

Usage: python ingest.py
"""
import sys

from rag import config
from rag.pipeline import ingest
from rag.vectorstore import index_stats


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    result = ingest()
    docs, chunks = result["documents"], result["chunks"]

    print("=" * 70)
    print("1. DOCUMENTS LOADED")
    print("=" * 70)
    for d in docs:
        n_chars = sum(len(p["text"]) for p in d["pages"])
        print(f"- {d['source']:<40} {d['n_pages']:>3} pages  {n_chars:>7} chars")
    print(f"TOTAL: {len(docs)} documents, {sum(d['n_pages'] for d in docs)} pages")

    print("\n" + "=" * 70)
    print("2. EXTRACTION / PREPROCESSING SAMPLE (document 1, page 1)")
    print("=" * 70)
    page = docs[0]["pages"][0]
    print("--- RAW ---\n" + page["raw_text"][:500])
    print("\n--- CLEAN ---\n" + page["text"][:500])

    print("\n" + "=" * 70)
    print("3. CHUNKING")
    print("=" * 70)
    print(f"chunk_size={config.CHUNK_SIZE} chunk_overlap={config.CHUNK_OVERLAP} "
          f"unit=characters  total_chunks={len(chunks)}")
    for c in chunks[:2]:
        print(f"\n[{c['id']}]  metadata={c['metadata']}\n{c['text'][:400]}")

    print("\n" + "=" * 70)
    print("4. EMBEDDINGS & INDEX")
    print("=" * 70)
    print(f"embedding model : {config.EMBEDDING_MODEL}")
    for key, value in index_stats().items():
        print(f"{key:<15}: {value}")


if __name__ == "__main__":
    main()
