"""Run the 5 tests of tests.json and write tests_results.md (to copy into the report).

Usage: python evaluate.py   (needs GROQ_API_KEY and a built index)
"""
import json
from pathlib import Path

from rag.pipeline import ask


def cell(text: str) -> str:
    return str(text).replace("\n", " ").replace("|", "/")


def main():
    tests = json.loads(Path("tests.json").read_text(encoding="utf-8"))
    rows = ["| Test | Question | Expected | Generated | Top-k retrieved (source p., score) | Cited sources |",
            "|---|---|---|---|---|---|"]
    for t in tests:
        r = ask(t["question"])
        retrieved = "; ".join(f"{c['source']} p.{c['page']} ({c['score']})" for c in r["chunks"])
        cited = "; ".join(f"{s} p.{p}" for s, p in r["sources"]) or "none"
        rows.append(
            f"| {t['id']} ({t['type']}) | {cell(t['question'])} | {cell(t['expected'])} | "
            f"{cell(r['answer'])} | {cell(retrieved)} | {cell(cited)} |"
        )
        print(f"{t['id']}: refused={r['refused']}\n{r['answer']}\n")
    Path("tests_results.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("Written to tests_results.md")


if __name__ == "__main__":
    main()
