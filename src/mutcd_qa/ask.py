"""Command-line search: python -m mutcd_qa.ask "your question" [--mode bm25]"""
import argparse

from .answer import generate_answer
from .retrieve import Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args()

    sections = Retriever(mode=args.mode).search_sections(args.question, k=args.k, per_section=2)
    for s in sections:
        print(f"\nSection {s['section']}  {s['title']}")
        for c in s["chunks"]:
            print(f"  [{c['type']}, P{int(c['para'])}, p.{c['page']}] {c['text'][:400]}")
    answer = generate_answer(args.question, sections)
    if answer:
        print("\nAnswer:\n" + answer)


if __name__ == "__main__":
    main()
