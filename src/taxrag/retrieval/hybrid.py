"""Hybrid retriever: exact references first, then BM25 and dense results fused with RRF.

Reciprocal Rank Fusion (Cormack et al., 2009) combines rankings without having to
calibrate BM25 scores against cosine similarities: score = sum(1 / (k + rank)).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25Index
from .references import lookup
from .text import expand_query

CHUNKS_FILE = Path(__file__).resolve().parents[3] / "data" / "processed" / "chunks.jsonl"


@dataclass
class Hit:
    chunk: dict
    score: float
    via: list[str] = field(default_factory=list)  # which retrievers found it

    @property
    def citation(self) -> str:
        return self.chunk["citation"]


def load_chunks(path: Path = CHUNKS_FILE) -> list[dict]:
    """Load the processed corpus, building it from data/raw/ on first use."""
    path = Path(path)
    if not path.exists():
        from ..ingest import build

        build(out_file=path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def rrf(rankings: dict[str, list[int]], k: int = 60) -> list[tuple[int, float, list[str]]]:
    scores: dict[int, float] = {}
    via: dict[int, list[str]] = {}
    for name, ranking in rankings.items():
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
            via.setdefault(idx, []).append(name)
    return sorted(((i, s, via[i]) for i, s in scores.items()), key=lambda x: -x[1])


# Amended laws that are central to the reform: the Constitution and ADCT, and the laws
# of the taxes being phased out (ICMS: LC 87/1996 "Lei Kandir"; ISS: LC 116/2003).
REFORM_TARGETS = re.compile(
    r"Constituição Federal|Ato das Disposições Constitucionais Transitórias"
    r"|Lei Complementar nº 87, de 13 de setembro de 1996|Lei Complementar nº 116, de 31 de julho de 2003"
)


def prior(chunk: dict) -> float:
    """Amendments the reform makes to other, peripheral laws (PIS/Cofins withholding,
    Simples tables, ...) rarely answer questions about the reform itself: rank them lower."""
    if chunk.get("amends_article") and not REFORM_TARGETS.search(chunk.get("amends", "")):
        return 0.5
    return 1.0


def make_retriever(chunks: list[dict] | None = None, embeddings: str | None = None) -> "HybridRetriever":
    """Retriever configured from the environment: dense search is added when
    EMBEDDINGS is set (e.g. gemini:gemini-embedding-001), lexical only otherwise."""
    from ..config import env

    chunks = chunks if chunks is not None else load_chunks()
    spec = embeddings if embeddings is not None else env("EMBEDDINGS")
    dense = None
    if spec and spec.lower() != "none":
        from .dense import DenseIndex, make_embedder

        dense = DenseIndex(chunks, make_embedder(spec))
    return HybridRetriever(chunks, dense=dense)


class HybridRetriever:
    def __init__(self, chunks: list[dict], dense=None, use_glossary: bool = True, candidates: int = 30):
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.dense = dense  # DenseIndex or None (lexical only)
        self.use_glossary = use_glossary
        self.candidates = candidates

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = expand_query(query) if self.use_glossary else query
        rankings = {"bm25": [i for i, _ in self.bm25.search(q, self.candidates)]}
        if self.dense is not None:
            rankings["dense"] = [i for i, _ in self.dense.search(query, self.candidates)]
        fused = sorted(((i, s * prior(self.chunks[i]), v) for i, s, v in rrf(rankings)), key=lambda x: -x[1])

        exact = lookup(self.chunks, query)
        hits = [Hit(self.chunks[i], float("inf"), ["reference"]) for i in exact]
        seen = set(exact)
        for i, score, via in fused:
            if i not in seen:
                hits.append(Hit(self.chunks[i], score, via))
                seen.add(i)
            if len(hits) >= k:
                break
        return hits[:k]
