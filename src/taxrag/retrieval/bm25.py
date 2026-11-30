"""Okapi BM25 over chunk text + citation + hierarchy (no external dependency)."""

from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


def chunk_document(chunk: dict) -> str:
    """What gets indexed: the provision, plus where it sits in the law."""
    hierarchy = " ".join(chunk.get("hierarchy", {}).values())
    # Section titles ("DA DEVOLUÇÃO PERSONALIZADA") describe the topic better than
    # any single provision, so they are counted twice.
    return f"{chunk['citation']} {hierarchy} {hierarchy} {chunk['text']}"


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        docs = [tokenize(chunk_document(c)) for c in chunks]
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = sum(self.len) / max(len(docs), 1)
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        terms = tokenize(query)
        scores: list[tuple[int, float]] = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]
