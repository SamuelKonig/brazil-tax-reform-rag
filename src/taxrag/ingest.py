"""Build the chunk corpus from the raw source files.

Usage:
    python -m taxrag.ingest            # reads data/raw/, writes data/processed/chunks.jsonl

Official texts live in data/raw/ (see data/raw/README.md for how to refresh them).
"""

from __future__ import annotations

import json
from pathlib import Path

from .legal_parser import parse_file

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

# One entry per legal source. `version` = date of the consolidated text you downloaded.
SOURCES = [
    {
        "doc_id": "LC 214/2025",
        "file": "lcp214.txt",
        "url": "https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm",
        "version": "2026-11-27",  # compiled text incl. LC 227/2026 and LC 235/2026
    },
    {
        "doc_id": "EC 132/2023",
        "file": "emc132.txt",
        "url": "https://www.planalto.gov.br/ccivil_03/constituicao/emendas/emc/emc132.htm",
        "version": "2026-11-27",
    },
]


def build(raw_dir: Path = RAW_DIR, out_file: Path = OUT_FILE) -> dict[str, int]:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with out_file.open("w", encoding="utf-8") as fh:
        for src in SOURCES:
            path = raw_dir / src["file"]
            if not path.exists():
                print(f"skip  {src['doc_id']}: {path.name} not found in {raw_dir}")
                continue
            chunks = parse_file(path, src["doc_id"], src["url"], src["version"])
            for c in chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            counts[src["doc_id"]] = len(chunks)
            print(f"ok    {src['doc_id']}: {len(chunks)} chunks")
    return counts


if __name__ == "__main__":
    build()
