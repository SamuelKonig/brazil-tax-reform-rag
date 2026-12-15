"""Retrieval evaluation against the expert question set.

Usage:
    python -m taxrag.eval_retrieval                      # lexical (BM25 + references + glossary)
    python -m taxrag.eval_retrieval --no-glossary        # ablation
    python -m taxrag.eval_retrieval --dense local:BAAI/bge-m3
    python -m taxrag.eval_retrieval --dense openai:text-embedding-3-small

A question counts as a hit@k when any provision in its `sources` appears among the
top-k retrieved chunks (split parts of one article share its citation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .retrieval import HybridRetriever, load_chunks

QUESTIONS = Path(__file__).resolve().parents[2] / "eval" / "questions.jsonl"
KS = (1, 3, 5, 10)


def evaluate(retriever: HybridRetriever, questions: list[dict], max_k: int = 10) -> dict:
    rows = []
    for q in questions:
        cites = [h.citation for h in retriever.search(q["question"], k=max_k)]
        ranks = [cites.index(s) + 1 for s in q["sources"] if s in cites]
        first = min(ranks) if ranks else None
        rows.append({"id": q["id"], "first_hit_rank": first, "retrieved": cites[:5],
                     "covered_sources": f"{len(ranks)}/{len(q['sources'])}"})
    n = len(rows)
    summary = {f"hit@{k}": round(sum(1 for r in rows if r["first_hit_rank"] and r["first_hit_rank"] <= k) / n, 3) for k in KS}
    summary["MRR@10"] = round(sum(1 / r["first_hit_rank"] for r in rows if r["first_hit_rank"]) / n, 3)
    return {"summary": summary, "per_question": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dense", default=None, help="embeddings backend, e.g. gemini:gemini-embedding-001 (default: lexical only)")
    parser.add_argument("--no-glossary", action="store_true")
    parser.add_argument("--json", action="store_true", help="print full JSON report")
    args = parser.parse_args()

    chunks = load_chunks()
    dense = None
    if args.dense:
        from .retrieval.dense import DenseIndex, make_embedder

        dense = DenseIndex(chunks, make_embedder(args.dense))
    retriever = HybridRetriever(chunks, dense=dense, use_glossary=not args.no_glossary)
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line]
    report = evaluate(retriever, questions)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    mode = ("hybrid " + args.dense) if args.dense else "lexical"
    print(f"Mode: {mode} | glossary: {not args.no_glossary} | questions: {len(questions)}")
    print("  ".join(f"{k}={v}" for k, v in report["summary"].items()))
    for r in report["per_question"]:
        rank = r["first_hit_rank"] or "miss"
        print(f"  {r['id']}  first hit: {rank!s:>4}  sources in top-10: {r['covered_sources']}")


if __name__ == "__main__":
    main()
