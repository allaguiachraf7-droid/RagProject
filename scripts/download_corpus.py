"""Download the corpus PDFs into corpus/ and print their page counts.

Usage: python scripts/download_corpus.py
"""
import urllib.request
from pathlib import Path

import pymupdf as fitz

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"

DOCUMENTS = {
    "attention_is_all_you_need.pdf": "https://arxiv.org/pdf/1706.03762",
    "sentence_bert.pdf": "https://arxiv.org/pdf/1908.10084",
    "dense_passage_retrieval.pdf": "https://arxiv.org/pdf/2004.04906",
}


def main():
    CORPUS_DIR.mkdir(exist_ok=True)
    total = 0
    for name, url in DOCUMENTS.items():
        target = CORPUS_DIR / name
        if not target.exists():
            print(f"Downloading {name} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                target.write_bytes(resp.read())
        with fitz.open(target) as pdf:
            n = len(pdf)
        total += n
        print(f"{name:<40} {n:>3} pages  {target.stat().st_size / 1024:.0f} KB  {url}")
    print(f"Total: {total} pages")


if __name__ == "__main__":
    main()
