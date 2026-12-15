"""The evaluation set must only cite provisions that exist in the corpus."""

import json
from pathlib import Path

from taxrag.legal_parser import parse_file

ROOT = Path(__file__).resolve().parents[1]


def test_every_eval_source_exists_in_corpus():
    citations = set()
    for name, doc in [("lcp214.txt", "LC 214/2025"), ("emc132.txt", "EC 132/2023")]:
        citations |= {c.citation for c in parse_file(ROOT / "data" / "raw" / name, doc)}
    questions = [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len({q["id"] for q in questions}) == len(questions)
    missing = [(q["id"], s) for q in questions for s in q["sources"] if s not in citations]
    assert not missing, missing
