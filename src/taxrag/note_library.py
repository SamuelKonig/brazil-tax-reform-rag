"""Technical notes from a folder of official PDFs, indexed on first use.

The newest version of each note is chosen by the version in the file name. Reading a note
takes some seconds, so it runs in the background and the result is cached in
data/processed/, keyed by the content of the file. Text stays on this machine.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .retrieval.bm25 import BM25Index
from .retrieval.text import fold
from .technical_note import PARSER_VERSION, Item, parse_pdf

log = logging.getLogger("taxrag.notes")

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
FILE_NAME = re.compile(r"(?<!\d)(\d{4}\.\d{3})\D.*?v(\d+)\.(\d+)", re.IGNORECASE)
SUPPORTED = ("2025.002",)  # notes whose parsing was checked against the PDF
KINDS = {"rule": "regra", "field": "campo", "text": "texto"}


class NoteUnavailable(RuntimeError):
    pass


@dataclass
class Note:
    number: str
    version: str
    items: list[Item]
    index: BM25Index = field(init=False, repr=False)

    def __post_init__(self):
        self.index = BM25Index([
            {"citation": f"{i.ref} {i.data.get('tag', '')}",
             "text": " ".join([*i.data.values(), i.section, "" if not i.removed else i.removed_text])}
            for i in self.items
        ])
        self.by_id = {i.ref: i for i in self.items if i.kind == "field" and not i.removed}

    def path(self, item: Item) -> str:
        """Where a field sits: "W34 IBSCBSTot > W35 vBCIBSCBS"."""
        chain, seen = [], set()
        while item and item.ref not in seen:
            seen.add(item.ref)
            chain.append(f"{item.ref} {item.data.get('tag', '')}".strip())
            parent = item.data.get("parent", "")
            item = self.by_id.get(parent)
            if item is None and parent:
                chain.append(parent)  # the parent belongs to the base layout, not to this note
        return " > ".join(reversed(chain))

    def to_dict(self, item: Item, max_text: int | None = None) -> dict:
        name = KINDS[item.kind] if item.kind == "text" else f"{KINDS[item.kind]} {item.ref}"
        out = {"citation": f"NT {self.number} v{self.version}, {name}, p. {item.page}", "kind": item.kind,
               "ref": item.ref, "status": "removed" if item.removed else "valid", "section": item.section}
        if item.kind == "field" and not item.removed:
            out["path"] = self.path(item)
        out |= item.data
        if item.removed_text:
            out["removed_text"] = item.removed_text
        if max_text:
            for key in ("text", "removed_text", "notes"):
                if len(out.get(key, "")) > max_text:
                    out[key] = out[key][:max_text] + " [...]"
        return out

    def lookup(self, reference: str) -> list[Item]:
        """Rule code (UB56-20), field name (vBCIBSCBS), field id (W35) or rejection number (1037)."""
        wanted = {t.lower() for t in re.findall(r"[A-Za-z0-9][\w.]*(?:-\d+[a-z]?)?", reference)}
        found = []
        for i in self.items:
            if i.kind == "text":
                continue
            keys = {i.ref.lower(), i.data.get("tag", "").lower()}
            if i.kind == "rule":
                keys.add(i.data.get("message", ""))
            if (keys - {""}) & wanted:
                found.append(i)
        return found

    def rules_about(self, tag: str) -> list[str]:
        name = re.compile(rf"(?<!\w){re.escape(tag)}(?!\w)")
        return [i.ref for i in self.items if i.kind == "rule" and not i.removed and name.search(i.data.get("text", ""))]

    def search(self, query: str, kind: str | None = None, k: int = 8) -> list[Item]:
        hits = self.index.search(fold(query), len(self.items))
        return [self.items[i] for i, _ in hits if kind is None or self.items[i].kind == kind][:k]


class NoteLibrary:
    def __init__(self, folder: str | Path, cache_dir: Path = CACHE_DIR, parse=parse_pdf):
        self.folder = Path(folder).expanduser() if folder else None
        self.cache_dir = cache_dir
        self.parse = parse
        self.notes: dict[str, tuple[tuple, Note]] = {}  # number -> (file signature, note)
        self.jobs: dict[str, threading.Thread] = {}
        self.errors: dict[str, tuple[tuple, str]] = {}
        self.lock = threading.Lock()

    def newest(self, number: str) -> tuple[Path, str, tuple]:
        if self.folder is None:
            raise NoteUnavailable("TECH_NOTES_DIR is not set in .env, so the text of the technical notes is not available.")
        found = []
        try:
            for p in self.folder.iterdir():
                m = FILE_NAME.search(p.name) if p.suffix.lower() == ".pdf" else None
                if m and m[1] == number:
                    stat = p.stat()
                    found.append(((int(m[2]), int(m[3])), stat.st_mtime_ns, p, stat.st_size))
        except OSError as exc:
            raise NoteUnavailable(f"Could not read {self.folder}: {exc}") from exc
        if not found:
            raise NoteUnavailable(f"No PDF of NT {number} in {self.folder}.")
        (major, minor), mtime, path, size = max(found, key=lambda f: f[:2])
        return path, f"{major}.{minor:02d}", (path.name, mtime, size)

    def _load(self, number: str, path: Path, version: str, signature: tuple) -> None:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            cache = self.cache_dir / f"nt_{number}_v{version}_{digest}_p{PARSER_VERSION}.json"
            if cache.exists():
                items = [Item(**i) for i in json.loads(cache.read_text(encoding="utf-8"))]
            else:
                items = self.parse(path)
                if not any(i.kind == "rule" for i in items):
                    raise ValueError("no validation rules found: the layout of the PDF may have changed")
                cache.parent.mkdir(parents=True, exist_ok=True)
                partial = cache.with_suffix(".tmp")
                partial.write_text(json.dumps([i.to_dict() for i in items], ensure_ascii=False), encoding="utf-8")
                partial.replace(cache)
            self.notes[number] = (signature, Note(number, version, items))
        except Exception as exc:
            log.exception("could not index NT %s", number)
            self.errors[number] = (signature, f"{type(exc).__name__}: {exc}")

    def prepare(self, number: str) -> threading.Thread | None:
        """Start indexing the newest version, unless it is ready, running or has just failed."""
        path, version, signature = self.newest(number)
        with self.lock:
            if self.notes.get(number, (None,))[0] == signature or self.errors.get(number, (None,))[0] == signature:
                return None
            job = self.jobs.get(number)
            if job is None or not job.is_alive():
                job = threading.Thread(target=self._load, args=(number, path, version, signature), daemon=True)
                self.jobs[number] = job
                job.start()
            return job

    def get(self, number: str, wait: float = 25) -> tuple[Note, list[str]]:
        """(note, warnings). Waits a little; a client would give up on a long call."""
        if number not in SUPPORTED:
            raise NoteUnavailable(f"The text of NT {number} is not indexed yet. Available: {', '.join(SUPPORTED)}.")
        job = self.prepare(number)
        if job:
            job.join(wait)
        version, signature = self.newest(number)[1:]
        ready = self.notes.get(number)
        failed = self.errors.get(number)
        if ready and ready[0] == signature:
            return ready[1], []
        reason = f"could not be read ({failed[1]})" if failed and failed[0] == signature else "is still being indexed"
        if ready:
            return ready[1], [f"v{version} {reason}. This answer uses v{ready[1].version}."]
        raise NoteUnavailable(f"NT {number} v{version} {reason}." + ("" if "indexed" not in reason else " Try again in a minute."))
