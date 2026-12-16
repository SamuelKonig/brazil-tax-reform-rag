"""Answer questions from the retrieved provisions, with mandatory citations.

The model receives numbered sources ([S1], [S2], ...) and must reply in JSON:

    {"status": "answered" | "partial" | "not_found",
     "answer": "...",
     "sources": ["S1", "S3"]}

Citations are then checked in code: ids the model invents are dropped, and an
"answered" reply that cites nothing valid is downgraded, because an uncited
claim about tax law is not an answer this system should give.

Usage:
    python -m taxrag.answer "Quais as alíquotas de IBS e CBS em 2026?"
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

from .llm import LLM, make_llm, parse_json
from .retrieval import Hit, HybridRetriever, make_retriever

MAX_SOURCE_CHARS = 2500

SYSTEM_PROMPT = """You answer questions about Brazil's consumption tax reform (EC 132/2023 and LC 214/2025) \
using ONLY the numbered sources provided by the user.

Rules:
1. Every statement must be supported by the sources. Do not use outside knowledge, even if you believe it is true.
2. Cite the sources you used by their ids (e.g. "S2"). Cite only sources that actually support the answer.
3. If the sources answer only part of the question, set status to "partial" and say what is missing.
4. If the sources do not answer the question, set status to "not_found" and say so. Never guess numbers, \
rates or dates.
5. Answer in the language of the question, concisely (at most about 120 words), quoting rates, dates and \
conditions exactly as written in the sources.
6. This is not tax advice; do not give recommendations.

Reply with a JSON object: {"status": "answered" | "partial" | "not_found", "answer": "...", "sources": ["S1", ...]}"""


@dataclass
class Answer:
    question: str
    status: str
    text: str
    citations: list[str] = field(default_factory=list)  # legal citations, e.g. "LC 214/2025, art. 31"
    source_ids: list[str] = field(default_factory=list)  # S-ids the model cited (valid ones)
    invalid_ids: list[str] = field(default_factory=list)  # S-ids the model invented
    context: list[Hit] = field(default_factory=list)
    model: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question, "status": self.status, "answer": self.text,
            "citations": self.citations, "source_ids": self.source_ids, "invalid_ids": self.invalid_ids,
            "retrieved": [h.citation for h in self.context], "model": self.model, "error": self.error,
        }


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        text = hit.chunk["text"]
        if len(text) > MAX_SOURCE_CHARS:
            text = text[:MAX_SOURCE_CHARS] + " [...]"
        blocks.append(f"[S{i}] {hit.citation}\n{text}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


SOURCE_REF_RE = re.compile(r"[\[\(]\s*(S\d+(?:\s*[,;e]\s*S\d+)*)\s*[\]\)]", re.IGNORECASE)


def replace_source_ids(text: str, hits: list[Hit]) -> str:
    """Turn "[S4]" / "(S1, S3)" in the answer into the legal citations they stand for."""

    def repl(m: re.Match) -> str:
        cites = []
        for sid in re.findall(r"S(\d+)", m.group(1), flags=re.IGNORECASE):
            i = int(sid) - 1
            if 0 <= i < len(hits) and hits[i].citation not in cites:
                cites.append(hits[i].citation)
        return f"({'; '.join(cites)})" if cites else ""

    return re.sub(r"\s+([.,;])", r"\1", SOURCE_REF_RE.sub(repl, text)).strip()


class Answerer:
    def __init__(self, retriever: HybridRetriever | None = None, llm: LLM | None = None, k: int = 8):
        self.retriever = retriever or make_retriever()
        self.llm = llm or make_llm()
        self.k = k

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question, k=self.k)
        raw = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, hits), json_output=True)
        try:
            data = parse_json(raw)
        except ValueError as exc:
            return Answer(question, "error", raw, context=hits, model=self.llm.name, error=str(exc))

        ids = [str(s).strip().strip("[]").upper() for s in data.get("sources", [])]
        valid = {f"S{i}" for i in range(1, len(hits) + 1)}
        good = list(dict.fromkeys(s for s in ids if s in valid))
        bad = [s for s in ids if s not in valid]
        status = str(data.get("status", "answered")).lower()
        if status not in {"answered", "partial", "not_found"}:
            status = "answered"
        if status in {"answered", "partial"} and not good:
            status = "uncited"  # a claim without a valid source is not accepted as an answer
        citations = list(dict.fromkeys(hits[int(s[1:]) - 1].citation for s in good))
        text = replace_source_ids(str(data.get("answer", "")), hits)
        return Answer(question, status, text, citations, good, bad,
                      context=hits, model=self.llm.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the tax reform")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=8, help="number of provisions given to the model")
    args = parser.parse_args()
    answerer = Answerer(k=args.k)
    mode = "hybrid (BM25 + dense)" if answerer.retriever.dense is not None else "lexical only"
    print(f"Retrieval: {mode} | model: {answerer.llm.name}\n")
    ans = answerer.ask(args.question)
    print(f"[{ans.status}] {ans.text}\n")
    for c in ans.citations:
        print(f"  - {c}")
    if ans.invalid_ids:
        print(f"  (ignored invented source ids: {ans.invalid_ids})")


if __name__ == "__main__":
    main()
