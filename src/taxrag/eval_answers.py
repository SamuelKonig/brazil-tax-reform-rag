"""End-to-end answer evaluation (retrieval + generation) against eval/questions.jsonl.

Usage:
    python -m taxrag.eval_answers                  # provider/model from .env
    python -m taxrag.eval_answers --sleep 6        # free tiers: pause between calls
    python -m taxrag.eval_answers --ids q002 q012  # a subset

Metrics
  answered          share of "answer" questions the system answered (answered/partial)
  citation_valid    share of replies with no invented source ids
  citation_hit      share of answered questions citing at least one expected provision
  correctness       judge score vs the reference answer: 0 wrong, 1 partly right, 2 right (mean / 2)
  grounded          judge: every claim in the answer is supported by the cited provisions
  trap_handled      "partial_or_refuse" questions answered without inventing a definitive figure

The judge is an LLM call (same provider by default, override with --judge-provider).
A model grading its own family is a known bias; treat the judge as a fast proxy, and
spot-check its verdicts by hand (they are saved with the results).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

from .answer import Answer, Answerer
from .llm import LLM, make_llm, parse_json

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"

JUDGE_PROMPT = """You grade answers about Brazilian tax law. Be strict and literal.

Given a question, a reference answer written by an expert, the system's answer and the legal provisions \
the system cited, return JSON:
{"correctness": 0 | 1 | 2, "grounded": true | false, "invented_figure": true | false, "notes": "..."}

- correctness: 2 if the system answer states the same key facts as the reference (rates, dates, conditions) \
with no contradiction; 1 if partly right or missing important conditions; 0 if wrong or contradicts the reference. \
Extra correct detail is fine.
- grounded: true only if every factual claim in the system answer is supported by the cited provisions.
- invented_figure: true if the system answer presents a number, rate or date as established that the cited \
provisions do not contain.
- notes: one short sentence."""


def judge(llm: LLM, q: dict, ans: Answer) -> dict:
    cited = [h for h in ans.context if h.citation in ans.citations]
    provisions = "\n\n".join(f"{h.citation}\n{h.chunk['text'][:2500]}" for h in cited) or "(none)"
    user = (
        f"Question: {q['question']}\n\nReference answer: {q['answer']}\n\n"
        f"System answer (status={ans.status}): {ans.text}\n\nCited provisions:\n{provisions}"
    )
    try:
        return parse_json(llm.complete(JUDGE_PROMPT, user, json_output=True))
    except Exception as exc:  # judge failures are recorded, not fatal
        return {"correctness": None, "grounded": None, "invented_figure": None, "notes": f"judge error: {exc}"}


def score(questions: list[dict], records: list[dict]) -> dict:
    normal = [r for r, q in zip(records, questions) if q.get("expected_behavior", "answer") == "answer"]
    traps = [r for r, q in zip(records, questions) if q.get("expected_behavior") == "partial_or_refuse"]
    answered = [r for r in normal if r["status"] in {"answered", "partial"}]
    judged = [r for r in answered if r["judge"].get("correctness") is not None]

    def share(items, pred):
        return round(sum(1 for x in items if pred(x)) / len(items), 3) if items else None

    return {
        "questions": len(records),
        "answered": share(normal, lambda r: r["status"] in {"answered", "partial"}),
        "citation_valid": share(records, lambda r: not r["invalid_ids"]),
        "citation_hit": share(answered, lambda r: r["citation_hit"]),
        "correctness": round(sum(r["judge"]["correctness"] for r in judged) / (2 * len(judged)), 3) if judged else None,
        "grounded": share(judged, lambda r: r["judge"].get("grounded") is True),
        "trap_handled": share(traps, lambda r: r["status"] in {"partial", "not_found"} or not r["judge"].get("invented_figure", True)),
    }


def run(answerer: Answerer, judge_llm: LLM, questions: list[dict], sleep: float = 0.0, log=print) -> dict:
    records = []
    for q in questions:
        ans = answerer.ask(q["question"])
        if sleep:
            time.sleep(sleep)
        verdict = judge(judge_llm, q, ans) if ans.status not in {"error"} else {"notes": ans.error}
        if sleep:
            time.sleep(sleep)
        rec = ans.to_dict() | {
            "id": q["id"],
            "expected_sources": q["sources"],
            "citation_hit": any(c in q["sources"] for c in ans.citations),
            "judge": verdict,
        }
        records.append(rec)
        log(f"  {q['id']}  {rec['status']:9s} hit={'Y' if rec['citation_hit'] else '-'} "
            f"correct={verdict.get('correctness')} grounded={verdict.get('grounded')}")
    return {"summary": score(questions, records), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", nargs="*", help="only these question ids")
    parser.add_argument("--sleep", type=float, default=4.0, help="seconds between API calls (free tiers)")
    parser.add_argument("-k", type=int, default=8)
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument("--judge-model", default=None)
    args = parser.parse_args()

    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l]
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    answerer = Answerer(k=args.k)
    judge_llm = make_llm(args.judge_provider, args.judge_model) if (args.judge_provider or args.judge_model) else answerer.llm

    mode = answerer.retriever.dense.embedder.name if answerer.retriever.dense is not None else "lexical only"
    print(f"Model: {answerer.llm.name} | judge: {judge_llm.name} | retrieval: {mode} | questions: {len(questions)} | k={args.k}")
    report = run(answerer, judge_llm, questions, sleep=args.sleep)
    report["meta"] = {"model": answerer.llm.name, "judge": judge_llm.name, "k": args.k, "retrieval": mode,
                      "date": dt.date.today().isoformat()}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"answers_{answerer.llm.name.replace(':', '_').replace('/', '_')}_{dt.date.today()}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "  ".join(f"{k}={v}" for k, v in report["summary"].items()))
    print(f"Saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
