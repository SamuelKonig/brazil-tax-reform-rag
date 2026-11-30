"""Exact legal references in the query ("art. 31 da LC 214", "anexo I", "ADCT art. 125").

Embeddings are bad at "art. 26 § 3º": the number carries the meaning. When the
user names a provision, it is looked up directly and placed first.
"""

from __future__ import annotations

import re

from .text import fold

ART_RE = re.compile(r"\bart(?:igo)?s?\.?\s*(\d+(?:\.\d+)?)\s*[ºo°]?\s*(-\s*[a-z])?", re.IGNORECASE)
ANNEX_RE = re.compile(r"\banexo\s+([ivxlc]+)\b", re.IGNORECASE)
DOC_HINTS = {
    "LC 214/2025": re.compile(r"\b(lc|lei complementar)\s*(n[ºo°.]?\s*)?214\b"),
    "EC 132/2023": re.compile(r"\b(ec|emenda constitucional)\s*(n[ºo°.]?\s*)?132\b"),
}
TARGET_HINTS = {
    "Ato das Disposições Constitucionais Transitórias": re.compile(r"\badct\b"),
    "Constituição Federal": re.compile(r"\b(cf|constituicao)\b"),
}


def find_references(query: str) -> dict:
    folded = fold(query)
    articles = [m.group(1).replace(".", "") + (m.group(2) or "").replace(" ", "").upper() for m in ART_RE.finditer(folded)]
    annexes = [m.group(1).upper() for m in ANNEX_RE.finditer(folded)]
    docs = [d for d, rx in DOC_HINTS.items() if rx.search(folded)]
    targets = [t for t, rx in TARGET_HINTS.items() if rx.search(folded)]
    return {"articles": articles, "annexes": annexes, "docs": docs, "targets": targets}


def lookup(chunks: list[dict], query: str) -> list[int]:
    """Indexes of chunks matching the references named in the query."""
    ref = find_references(query)
    if not ref["articles"] and not ref["annexes"]:
        return []
    hits = []
    for i, c in enumerate(chunks):
        if ref["docs"] and c["doc_id"] not in ref["docs"]:
            continue
        if c.get("annex"):
            if c["annex"] in ref["annexes"]:
                hits.append(i)
            continue
        if ref["targets"]:
            # "art. 125 do ADCT" -> provision quoted inside the amendment
            if c.get("amends") in ref["targets"] and c.get("amends_article") in ref["articles"]:
                hits.append(i)
        elif not c.get("amends_article") and c["article"] in ref["articles"]:
            hits.append(i)
    return hits
