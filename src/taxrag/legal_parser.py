"""Parse Brazilian legislation (Planalto HTML pages) into article-level chunks.

Why article-level: legal questions are answered by specific provisions
("art. 26, § 3º"), so each chunk must map to a citable article and carry its
place in the hierarchy (Livro > Título > Capítulo > Seção > Subseção).

Planalto pages keep revoked or amended wording inside <strike>/<s>/<del> tags;
that text is dropped so the index only holds the provision in force.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup

# "Art. 1º", "Art. 10.", "Art. 26-A.", "Art. 1o" (older pages use 'o' for 'º')
ARTICLE_RE = re.compile(r"^Art\.\s*(\d+(?:\.\d+)?)\s*([ºo°])?\s*(-[A-Z])?\s*[\.\-–]?\s*", re.IGNORECASE)
HEADING_LEVELS = [
    ("livro", re.compile(r"^LIVRO\s+[IVXLCDM]+\b", re.IGNORECASE)),
    ("titulo", re.compile(r"^T[ÍI]TULO\s+[IVXLCDM]+\b", re.IGNORECASE)),
    ("capitulo", re.compile(r"^CAP[ÍI]TULO\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
    ("secao", re.compile(r"^Se[çc][ãa]o\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
    ("subsecao", re.compile(r"^Subse[çc][ãa]o\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
]
LEVEL_NAMES = [name for name, _ in HEADING_LEVELS]
STRUCK_TAGS = ["strike", "s", "del"]
EMPTY_LABEL_RE = re.compile(r"^(§\s*\d+[ºo°]?|[IVXLCDM]+\s*-|[a-z]\))\s*[\.;:]?$")


@dataclass
class Chunk:
    doc_id: str
    article: str  # e.g. "26", "26-A"
    text: str
    hierarchy: dict[str, str] = field(default_factory=dict)
    part: int = 0  # >0 when a long article was split
    source_url: str = ""
    version: str = ""

    @property
    def chunk_id(self) -> str:
        suffix = f"#p{self.part}" if self.part else ""
        return f"{self.doc_id}:art{self.article}{suffix}"

    @property
    def citation(self) -> str:
        return f"{self.doc_id}, art. {self.article}"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "article": self.article,
            "part": self.part,
            "citation": self.citation,
            "hierarchy": self.hierarchy,
            "text": self.text,
            "source_url": self.source_url,
            "version": self.version,
        }


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def html_to_lines(html: str) -> list[str]:
    """Return the visible paragraphs of a Planalto page, revoked text removed."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", *STRUCK_TAGS]):
        tag.decompose()
    blocks = soup.find_all(["p", "h1", "h2", "h3", "h4", "li"]) or [soup.body or soup]
    lines = [_normalize(b.get_text(" ")) for b in blocks]
    # A paragraph whose wording was entirely struck leaves only its label ("§ 2º").
    return [ln for ln in lines if ln and not EMPTY_LABEL_RE.match(ln)]


def _article_id(match: re.Match) -> str:
    return match.group(1).replace(".", "") + (match.group(3) or "").upper()


def parse_lines(lines: list[str], doc_id: str, source_url: str = "", version: str = "",
                max_chars: int = 3000) -> list[Chunk]:
    hierarchy: dict[str, str] = {}
    pending_heading: str | None = None  # level whose title is on the next line
    chunks: list[Chunk] = []
    current: Chunk | None = None

    def flush():
        if current and current.text:
            chunks.extend(_split_long(current, max_chars))

    for line in lines:
        level = next((name for name, rx in HEADING_LEVELS if rx.match(line)), None)
        if level:
            flush()
            current = None
            idx = LEVEL_NAMES.index(level)
            for deeper in LEVEL_NAMES[idx:]:
                hierarchy.pop(deeper, None)
            hierarchy[level] = line
            pending_heading = level
            continue

        art = ARTICLE_RE.match(line)
        if art:
            flush()
            pending_heading = None
            current = Chunk(doc_id=doc_id, article=_article_id(art), text=line,
                            hierarchy=dict(hierarchy), source_url=source_url, version=version)
            continue

        if pending_heading and current is None and len(line) < 200:
            # Heading title on its own line, e.g. "CAPÍTULO I" / "DISPOSIÇÕES PRELIMINARES"
            hierarchy[pending_heading] = f"{hierarchy[pending_heading]} - {line}"
            pending_heading = None
            continue

        if current is not None:
            current.text = f"{current.text}\n{line}"

    flush()
    return chunks


def _split_long(chunk: Chunk, max_chars: int) -> list[Chunk]:
    """Split very long articles at paragraph boundaries, repeating the caput."""
    if len(chunk.text) <= max_chars:
        return [chunk]
    lines = chunk.text.split("\n")
    caput, rest = lines[0], lines[1:]
    parts, buf = [], [caput]
    for ln in rest:
        if sum(len(x) for x in buf) + len(ln) > max_chars and len(buf) > 1:
            parts.append(buf)
            buf = [f"{caput[:200]} [...]"]
        buf.append(ln)
    parts.append(buf)
    return [
        Chunk(doc_id=chunk.doc_id, article=chunk.article, text="\n".join(p), hierarchy=chunk.hierarchy,
              part=i + 1, source_url=chunk.source_url, version=chunk.version)
        for i, p in enumerate(parts)
    ]


def read_planalto_html(path: Path) -> str:
    """Planalto pages are usually windows-1252; fall back gracefully."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8", "windows-1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_file(path: Path, doc_id: str, source_url: str = "", version: str = "") -> list[Chunk]:
    return parse_lines(html_to_lines(read_planalto_html(path)), doc_id, source_url, version)
