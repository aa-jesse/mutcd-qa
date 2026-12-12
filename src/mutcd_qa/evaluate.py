"""Evaluate section-level retrieval on eval/questions.json.

Metrics:
  top-1 / top-3 / top-5 accuracy: a gold section appears in the first k ranked sections
  MRR: mean reciprocal rank of the first gold section (0 if outside top 10)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .retrieve import Retriever


def evaluate(retriever: Retriever, questions: list[dict], k_max: int = 10) -> dict:
    rows = []
    for q in questions:
        ranked = [s["section"] for s in retriever.search_sections(q["question"], k=k_max, per_section=1)]
        rank = next((i + 1 for i, s in enumerate(ranked) if s in q["gold"]), None)
        rows.append({"id": q["id"], "question": q["question"], "gold": q["gold"],
                     "top5": ranked[:5], "rank": rank})
    n = len(rows)
    summary = {f"top{k}": sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in (1, 3, 5)}
    summary["mrr"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    summary["n"] = n
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--out", default=None, help="write full results JSON here")
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    res = evaluate(Retriever(args.chunks, mode=args.mode), questions)
    s = res["summary"]
    print(f"mode={args.mode}  n={s['n']}  top1={s['top1']:.0%}  top3={s['top3']:.0%}  "
          f"top5={s['top5']:.0%}  MRR={s['mrr']:.3f}")
    misses = [r for r in res["rows"] if not r["rank"] or r["rank"] > 1]
    if misses:
        print("\nNot ranked first:")
        for r in misses:
            print(f"  Q{r['id']:>2} rank={r['rank'] or '>10':>3} gold={','.join(r['gold'])} "
                  f"got={','.join(r['top5'][:3])}  {r['question']}")
    out = Path(args.out or f"eval/results_{args.mode}.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
