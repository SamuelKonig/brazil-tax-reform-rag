"""Reader for the "official base": what changes daily and is not in the law.

A separate monitoring agent keeps these JSON files in a folder (OFFICIAL_BASE_DIR), with
public data only:

    dados-publicos.json       technical notes (NT), reports (IT), joint acts, bills, court cases,
                              SAP regulatory entries (RCM) and SAP Notes
    agenda.json               deadlines and SAP deliveries, with links and required action
    catalogo-notas-sap.json   catalogue of tax reform SAP Notes by area
    conhecimento.json         explanations by topic (optional)

Google Drive for desktop may save a file as "agenda (1).json" when the old and the new version
coexist for a moment, so the newest of those names is used.

This module only reads. Files are reloaded when they change. While a sync is replacing
them, the last good version keeps being served, with a warning.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .retrieval.bm25 import BM25Index
from .retrieval.text import expand_query, fold, tokenize

FILES = {"data": "dados-publicos", "agenda": "agenda", "catalog": "catalogo-notas-sap", "topics": "conhecimento"}
OPTIONAL = {"topics"}
SECTIONS = {
    "notas_tecnicas": "technical_note", "informes_tecnicos": "technical_report", "atos": "act",
    "projetos_de_lei": "bill", "stf": "court_case", "rcm_sap": "sap_rcm",
}
TITLE_KEYS = ("titulo", "objeto", "ementa", "pedido")
STALE_AFTER_DAYS = 3

SAP_NOTE_RE = re.compile(r"\b\d{7}\b")
NOISE = {"n", "no", "num", "numero", "rfb", "cgibs", "mf", "de", "do", "da", "sap", "note", "nota", "kba"}

ABBREVIATIONS = {"ato tecnico conjunto": "atc", "atos conjuntos": "ato conjunto", "nota tecnica": "nt",
                 "informe tecnico": "it", "instrucao normativa": "in", "emenda constitucional": "ec"}


class BaseUnavailable(RuntimeError):
    pass


@dataclass
class Record:
    kind: str  # a value of SECTIONS, or topic | sap_note | agenda
    ref: str
    title: str
    data: dict[str, Any]
    text: str = field(repr=False, default="")

    def to_dict(self, max_text: int | None = None) -> dict[str, Any]:
        out = {"kind": self.kind, "ref": self.ref, "title": self.title, **self.data}
        text = out.get("texto", "")
        if max_text and len(text) > max_text:
            out["texto"] = text[:max_text] + f" [...] (get_official_item '{self.ref}' returns it all)"
        return out


def flatten(value: Any) -> str:
    """All the text inside a JSON value, without URLs."""
    if isinstance(value, dict):
        return " ".join(flatten(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(flatten(v) for v in value)
    return "" if isinstance(value, bool) or str(value).startswith("http") else str(value)


def ref_tokens(text: str) -> set[str]:
    """Tokens that identify a document: "Ato Conjunto RFB/CGIBS nº 15" -> {ato, conjunto, 15}."""
    folded = re.sub(r"\b\d{1,2}/\d{1,2}(/\d{4})?\b", " ", fold(text))  # "(15/12)" is a date, not act 15
    for name, short in ABBREVIATIONS.items():
        folded = folded.replace(name, short)
    # "nº 24 a 27" also names 25 and 26
    folded = re.sub(r"\bno (\d{1,3}) a (\d{1,3})\b",
                    lambda m: " ".join(map(str, range(int(m[1]), min(int(m[2]), int(m[1]) + 50) + 1))), folded)
    tokens = re.findall(r"\d+(?:\.\d+)*|[a-z]+", folded)
    return {t.lstrip("0") or t if t.isdigit() else t for t in tokens} - NOISE


def newest(folder: Path, stem: str) -> Path:
    """`stem.json` or `stem (N).json`, whichever was modified last."""
    name = re.compile(rf"{re.escape(stem)}(?: \(\d+\))?\.json")
    found = [p for p in folder.iterdir() if name.fullmatch(p.name)]
    if not found:
        raise FileNotFoundError(f"{stem}.json not found")
    return max(found, key=lambda p: p.stat().st_mtime_ns)


def build_records(raw: dict[str, dict]) -> list[Record]:
    records = []
    for section, kind in SECTIONS.items():
        for ref, item in raw["data"].get(section, {}).items():
            data = dict(item)
            key = next((k for k in TITLE_KEYS if k in data), None)
            records.append(Record(kind, ref, data.pop(key) if key else "", data))

    for topic in raw.get("topics", {}).get("secoes", []):
        records.append(Record("topic", topic["id"], topic["titulo"], {"texto": topic["texto"]}))

    notes: dict[str, dict] = {}
    for n in raw["catalog"]["notas"]:
        notes[n["n"]] = {"titulo": n["t"], "componente": n["c"], "area": n["g"]}
    for number, item in raw["data"].get("notas_sap", {}).items():
        known = notes.get(number, {})
        notes[number] = {**known, **item}
        if known and known["titulo"] != item.get("titulo"):
            notes[number]["assunto"] = known["titulo"]  # the catalogue may describe it in other words
    for number, item in notes.items():
        data = dict(item)
        title = data.pop("titulo", "")
        data.setdefault("link", f"https://me.sap.com/notes/{number}")
        records.append(Record("sap_note", number, title, data))

    for item in raw["agenda"]["itens"]:
        data = {k: v for k, v in item.items() if k not in {"item", "links"} and v}
        data["links"] = [link["u"] for link in item.get("links", [])]
        records.append(Record("agenda", item["item"], "", data))

    for r in records:
        r.text = f"{r.title} {flatten(r.data)}"
    return records


class OfficialBase:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder).expanduser() if folder else None
        self.signature: tuple | None = None
        self.records: list[Record] = []
        self.dates: dict[str, str] = {}
        self.warning = ""

    # ── loading ────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        if self.folder is None:
            raise BaseUnavailable("OFFICIAL_BASE_DIR is not set in .env, so the official base is not available.")
        try:
            paths = {}
            for key, stem in FILES.items():
                try:
                    paths[key] = newest(self.folder, stem)
                except FileNotFoundError:
                    if key not in OPTIONAL or not self.folder.is_dir():
                        raise
            signature = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in paths.values())
            if signature == self.signature:
                self.warning = ""
                return
            raw = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
            dates = {k: date.fromisoformat(d["posicao"]).isoformat() for k, d in raw.items()}
            records = build_records(raw)
            index = BM25Index([{"citation": f"{r.ref} {r.title}", "text": r.text} for r in records])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
            if not self.records:
                raise BaseUnavailable(f"Could not read the official base in {self.folder}. {problem}") from exc
            self.warning = f"The files could not be read just now ({problem}); using the last good version."
            return
        self.records, self.index, self.dates = records, index, dates
        self.signature, self.warning = signature, ""

    def status(self, today: date | None = None) -> dict[str, Any]:
        """Date of the data, to be shown with every answer."""
        oldest = min(self.dates.values())
        age = ((today or date.today()) - date.fromisoformat(oldest)).days
        warnings = [self.warning] if self.warning else []
        if len(set(self.dates.values())) > 1:
            warnings.append(f"The files have different dates: {self.dates}.")
        if age > STALE_AFTER_DAYS:
            warnings.append(f"The base is {age} days old: check the official source.")
        return {"base_date": oldest, "warnings": warnings}

    # ── queries ────────────────────────────────────────────────────────────

    def search(self, query: str, kind: str | None = None, k: int = 8) -> list[Record]:
        hits = self.index.search(expand_query(query), len(self.records))
        found = (self.records[i] for i, _ in hits)
        return [r for r in found if kind is None or r.kind == kind][:k]

    def lookup(self, reference: str) -> tuple[list[Record], list[Record]]:
        """(documents with that reference, agenda items that mention them)."""
        numbers = set(SAP_NOTE_RE.findall(reference))
        if numbers:
            docs = [r for r in self.records if r.kind == "sap_note" and r.ref in numbers]
            agenda = [r for r in self.records if r.kind == "agenda" and numbers & set(SAP_NOTE_RE.findall(f"{r.ref} {r.text}"))]
            return docs, agenda
        exact = [r for r in self.records if r.kind == "topic" and r.ref == reference.strip().lower()]
        if exact:
            return exact, []
        wanted = ref_tokens(reference)
        if not any(t[0].isdigit() for t in wanted):
            return [], []
        docs = [r for r in self.records if r.kind not in {"agenda", "sap_note", "topic"} and wanted <= ref_tokens(r.ref)]
        docs += [r for r in self.records if r.kind == "topic" and wanted <= ref_tokens(r.title)]
        agenda = [r for r in self.records if r.kind == "agenda" and wanted <= ref_tokens(r.ref)]
        return docs, agenda

    def deadlines(self, start: date, end: date, about: str = "") -> list[Record]:
        terms = set(tokenize(about))
        found = []
        for r in self.records:
            when = r.data.get("data", "")
            if r.kind != "agenda" or not when or not start <= date.fromisoformat(when) <= end:
                continue
            if terms <= set(tokenize(f"{r.ref} {r.text}")):
                found.append(r)
        return sorted(found, key=lambda r: r.data["data"])
