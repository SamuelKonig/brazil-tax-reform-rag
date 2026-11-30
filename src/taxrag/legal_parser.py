"""Parse Brazilian legislation (Planalto pages) into article-level chunks.

Why article-level: legal questions are answered by specific provisions
("art. 26, § 3º"), so each chunk maps to a citable article and carries its
place in the hierarchy (Livro > Título > Capítulo > Seção > Subseção).

Two input formats are supported:

* HTML saved from planalto.gov.br: revoked wording sits inside <strike>/<s>/<del>
  tags and is removed.
* Plain text copied from the page: strike-through formatting is lost, so the old
  wording appears right before the new one. A line tagged "(Redação dada ...)"
  replaces the preceding line(s) with the same label (Art./§/inciso/alínea).

Amendment notes such as "(Redação dada pela Lei Complementar nº 227, de 2026)"
are stripped from the text and kept as `amended_by` metadata. Vetoed and fully
revoked provisions are dropped.

Laws that amend other laws (EC 132 amends the Constitution; LC 214 amends the
CTN and others) quote the new wording ("“Art. 9º ..."). Each quoted article
becomes its own chunk, cited as "<law>, art. N (amending <target>, art. M)".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup

# "Art. 1º", "Art. 10.", "Art. 26-A.", "Art. 1o" (older pages use 'o' for 'º'), "Art. 1.001."
_ART = r"Art\.\s*(\d+(?:\.\d+)?)\s*([ºo°])?\s*(-[A-Z]+)?"
ARTICLE_RE = re.compile(rf"^{_ART}\s*[\.\-–]?\s*", re.IGNORECASE)
QUOTED_ARTICLE_RE = re.compile(rf"^[\"“”]\s*{_ART}", re.IGNORECASE)
HEADING_LEVELS = [
    ("livro", re.compile(r"^LIVRO\s+[IVXLCDM]+\b", re.IGNORECASE)),
    ("titulo", re.compile(r"^T[ÍI]TULO\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
    ("capitulo", re.compile(r"^CAP[ÍI]TULO\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
    ("secao", re.compile(r"^Se[çc][ãa]o\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
    ("subsecao", re.compile(r"^Subse[çc][ãa]o\s+[IVXLCDM]+(-[A-Z])?\b", re.IGNORECASE)),
]
LEVEL_NAMES = [name for name, _ in HEADING_LEVELS]
STRUCK_TAGS = ["strike", "s", "del"]

# Provision label at the start of a line: Art. N / § N / Parágrafo único / I - / a)
LABEL_RE = re.compile(
    rf"^({_ART}|§\s*\d+[ºo°]?(-[A-Z])?|Par[áa]grafo\s+[úu]nico|[IVXLCDM]+(-[A-Z])?\s*[-–]|[a-z](-[A-Z])?\))",
    re.IGNORECASE,
)
# "(Redação dada pela Lei Complementar nº 227, de 2026)", "(Incluído pela ...)", "(Vide ...)"
AMENDMENT_NOTE_RE = re.compile(
    r"\s*\((Reda[çc][ãa]o dada|Inclu[íi]d[oa]|Vide|Vig[êe]ncia|Produ[çc][ãa]o de efeitos)[^)]*\)", re.IGNORECASE
)
TRAILING_NOTE_RE = re.compile(r"\s*(Produ[çc][ãa]o de efeitos|Vig[êe]ncia)\s*$", re.IGNORECASE)
AMENDING_LAW_RE = re.compile(r"pel[ao]\s+(Lei Complementar|Lei|Emenda Constitucional|Medida Provisória)\s+n[ºo°]\s*([\d\.]+),\s*de\s+(\d{4})", re.IGNORECASE)
DROPPED_RE = re.compile(r"\((VETAD[OA]|Revogad[oa][^)]*)\)\s*[\.;]?\s*$", re.IGNORECASE)
DOTS_RE = re.compile(r"\.{5,}")
ANNEX_RE = re.compile(r"^ANEXO\s+([IVXLC]+)\s*$")
END_OF_BODY_RE = re.compile(r"^Bras[íi]lia,\s")
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
AMENDS_TARGET_RE = re.compile(r"^(?:A|O|As|Os)?\s*(.+?),?\s+passa(?:m)?\s+a\s+vigorar", re.IGNORECASE)

ABBREV = {"Lei Complementar": "LC", "Emenda Constitucional": "EC", "Lei": "Lei", "Medida Provisória": "MP"}


@dataclass
class Chunk:
    doc_id: str
    article: str  # e.g. "26", "26-A"
    text: str
    hierarchy: dict[str, str] = field(default_factory=dict)
    part: int = 0  # >0 when a long article was split
    source_url: str = ""
    version: str = ""
    amended_by: list[str] = field(default_factory=list)
    amends: str = ""  # target law when this chunk is a quoted amendment
    amends_article: str = ""
    annex: str = ""  # roman numeral when the chunk is an annex (table) of the law

    @property
    def chunk_id(self) -> str:
        if self.annex:
            return f"{self.doc_id}:anexo{self.annex}" + (f"#p{self.part}" if self.part else "")
        nested = f">art{self.amends_article}" if self.amends_article else ""
        suffix = f"#p{self.part}" if self.part else ""
        return f"{self.doc_id}:art{self.article}{nested}{suffix}"

    @property
    def citation(self) -> str:
        if self.annex:
            return f"{self.doc_id}, Anexo {self.annex}"
        base = f"{self.doc_id}, art. {self.article}"
        if self.amends_article:
            return f"{base} (amending {self.amends}, art. {self.amends_article})"
        return base

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "article": self.article,
            "part": self.part,
            "citation": self.citation,
            "hierarchy": self.hierarchy,
            "amended_by": self.amended_by,
            "amends": self.amends,
            "amends_article": self.amends_article,
            "annex": self.annex,
            "text": self.text,
            "source_url": self.source_url,
            "version": self.version,
        }


# ── input → lines ──────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", text).strip()


def html_to_lines(html: str) -> list[str]:
    """Visible paragraphs of a Planalto HTML page, with struck (revoked) text removed."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", *STRUCK_TAGS]):
        tag.decompose()
    blocks = soup.find_all(["p", "h1", "h2", "h3", "h4", "li"]) or [soup.body or soup]
    return [ln for ln in (_normalize(b.get_text(" ")) for b in blocks) if ln]


def text_to_lines(text: str) -> list[str]:
    return [ln for ln in (_normalize(x) for x in text.splitlines()) if ln]


def _label(line: str) -> str | None:
    m = LABEL_RE.match(line.lstrip("\"“”"))
    if not m:
        return None
    return re.sub(r"\s+|[ºo°]$|[-–]$", "", m.group(0)).lower().rstrip("-–")


def _rank(label: str) -> int:
    """Depth of a provision label: Art.=0, §/parágrafo=1, inciso=2, alínea=3."""
    if label.startswith("art."):
        return 0
    if label.startswith("§") or label.startswith("par"):
        return 1
    if re.match(r"^[ivxlcdm]+(-[a-z])?$", label.rstrip("-–")):
        return 2
    return 3


def clean_lines(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Resolve amendments: returns (line, amended_by) pairs with notes stripped.

    When a line carries "(Redação dada ...)", earlier lines with the same label
    are the superseded wording (plain-text copies lose the strike-through) and
    are removed. Vetoed/revoked provisions and placeholder dots are dropped.
    """
    out: list[tuple[str, list[str]]] = []
    for raw in lines:
        notes = AMENDMENT_NOTE_RE.findall(raw)
        laws = [f"{ABBREV.get(m.group(1).title(), m.group(1))} {m.group(2)}/{m.group(3)}"
                for m in AMENDING_LAW_RE.finditer(raw)]
        line = TRAILING_NOTE_RE.sub("", AMENDMENT_NOTE_RE.sub("", raw)).strip()
        line = DOTS_RE.sub(" [...] ", line).strip()
        line = re.sub(r"\s+", " ", line)

        replaces = any(n.lower().startswith("reda") for n in notes)
        label = _label(line)
        if replaces and label:
            # Remove the superseded wording: the previous line with the same label plus
            # anything subordinate to it (its old incisos/alíneas) that follows it.
            for j in range(len(out) - 1, -1, -1):
                prev = _label(out[j][0])
                if prev == label:
                    del out[j:]
                    break
                if prev is not None and _rank(prev) <= _rank(label):
                    break

        if label and not LABEL_RE.sub("", line.lstrip("\"“”"), count=1).strip(" .;:-–\"“”"):
            continue  # label only: its wording was struck out in the HTML
        if not line or re.fullmatch(r"[\"“”]?\s*\[\.\.\.\]\s*[\"“”]?\s*(\(NR\))?", line):
            continue
        if DROPPED_RE.search(line) and (label or line.startswith("(")):
            # "§ 8º (Revogado)." / "V - (VETADO);" / "Art. 495. (VETADO)."
            stripped = LABEL_RE.sub("", line.lstrip("\"“”"), count=1).strip(" .;-–")
            if DROPPED_RE.fullmatch(stripped) or DROPPED_RE.fullmatch(stripped + ")"):
                out.append(("__DROPPED_ARTICLE__" if label and label.startswith("art.") else "", []))
                continue
        out.append((line, sorted(set(laws))))
    return [(ln, laws) for ln, laws in out if ln]


# ── lines → chunks ─────────────────────────────────────────────────────────

def _roman(numeral: str) -> int:
    total = 0
    for a, b in zip(numeral, numeral[1:] + " "):
        v = ROMAN[a]
        total += -v if b != " " and ROMAN.get(b, 0) > v else v
    return total


def _annex_chunks(doc_id: str, numeral: str, lines: list[str], source_url: str, version: str,
                  max_chars: int = 1500) -> list[Chunk]:
    """Annexes are tables (NCM codes, product lists). Rows copied from the page come as
    "1" / "Arroz ..." pairs; they are joined into "1 - Arroz ..." and grouped into
    chunks of at most `max_chars`, each starting with the annex title."""
    rows: list[str] = []
    i = 0
    while i < len(lines):
        if re.fullmatch(r"\d{1,3}", lines[i]) and i + 1 < len(lines):
            rows.append(f"{lines[i]} - {lines[i + 1]}")
            i += 2
        else:
            rows.append(lines[i])
            i += 1
    title = rows[0] if rows else ""
    header = f"ANEXO {numeral} - {title}".strip(" -")
    body = rows[1:]
    parts: list[list[str]] = []
    buf: list[str] = []
    for row in body:
        if buf and sum(len(x) for x in buf) + len(row) > max_chars:
            parts.append(buf)
            buf = []
        buf.append(row)
    if buf or not parts:
        parts.append(buf)
    many = len(parts) > 1
    return [
        Chunk(doc_id=doc_id, article="", annex=numeral, text="\n".join([header, *p]),
              hierarchy={"anexo": header}, part=(n + 1) if many else 0,
              source_url=source_url, version=version)
        for n, p in enumerate(parts)
    ]


def _art_number(match: re.Match) -> int:
    return int(match.group(1).replace(".", ""))


def _article_id(match: re.Match) -> str:
    return match.group(1).replace(".", "") + (match.group(3) or "").upper()


def parse_lines(lines: list[str], doc_id: str, source_url: str = "", version: str = "",
                max_chars: int = 3000) -> list[Chunk]:
    hierarchy: dict[str, str] = {}
    pending_heading: str | None = None  # level whose title is on the next line
    chunks: list[Chunk] = []
    current: Chunk | None = None
    host: Chunk | None = None  # article whose caput introduces quoted amendments
    skip_article = False
    last_main = 0
    in_signature = False  # between "Brasília, ..." and the first annex
    annexes: list[tuple[str, list[str]]] = []

    def flush():
        if current and current.text:
            # Plain-text copies list a fully rewritten article twice (old, then new):
            # the later occurrence is the one in force.
            key = (current.article, current.amends_article)
            chunks[:] = [c for c in chunks if (c.article, c.amends_article) != key]
            lines = current.text.split("\n")
            current.text = "\n".join(lines[:1] + _dedupe_provisions(lines[1:]))
            chunks.extend(_split_long(current, max_chars))

    for line, laws in clean_lines(lines):
        annex = ANNEX_RE.match(line)
        if annex and _roman(annex.group(1)) == len(annexes) + 1:
            # Top-level annexes are numbered in sequence; "ANEXO I" inside annex XVIII
            # (a replaced annex of another law) does not match and stays as content.
            flush()
            current, host = None, None
            annexes.append((annex.group(1), []))
            continue
        if annexes:
            annexes[-1][1].append(line)
            continue
        if in_signature:
            continue
        if END_OF_BODY_RE.match(line):
            flush()  # signatures follow; they are not part of the last article
            current, host, in_signature = None, None, True
            continue

        if line == "__DROPPED_ARTICLE__":
            flush()
            current, host, skip_article = None, None, True
            continue

        quoted = QUOTED_ARTICLE_RE.match(line)
        if quoted and host is not None:
            flush()
            current = Chunk(doc_id=doc_id, article=host.article, text=line.strip("\"“”"),
                            hierarchy=dict(host.hierarchy), source_url=source_url, version=version,
                            amended_by=list(laws), amends=host.amends, amends_article=_article_id(quoted))
            continue

        level = next((name for name, rx in HEADING_LEVELS if rx.match(line)), None)
        if level:
            flush()
            current, host, skip_article = None, None, False
            idx = LEVEL_NAMES.index(level)
            for deeper in LEVEL_NAMES[idx:]:
                hierarchy.pop(deeper, None)
            hierarchy[level] = line
            pending_heading = level
            continue

        art = ARTICLE_RE.match(line)
        if art and host is not None and _art_number(art) != last_main + 1:
            # Unquoted article inside a quoted block (the quote opened on a heading line).
            flush()
            current = Chunk(doc_id=doc_id, article=host.article, text=line, hierarchy=dict(host.hierarchy),
                            source_url=source_url, version=version, amended_by=list(laws),
                            amends=host.amends, amends_article=_article_id(art))
            continue
        if art:
            last_main = _art_number(art)
            flush()
            pending_heading, skip_article = None, False
            current = Chunk(doc_id=doc_id, article=_article_id(art), text=line, hierarchy=dict(hierarchy),
                            source_url=source_url, version=version, amended_by=list(laws))
            target = AMENDS_TARGET_RE.match(ARTICLE_RE.sub("", line, count=1))
            host = current if target else None
            if host is not None:
                host.amends = target.group(1).strip()
            continue

        if pending_heading and current is None and len(line) < 200:
            # Heading title on its own line, e.g. "CAPÍTULO I" / "DISPOSIÇÕES PRELIMINARES"
            hierarchy[pending_heading] = f"{hierarchy[pending_heading]} - {line}"
            pending_heading = None
            continue

        if current is not None and not skip_article:
            current.text = f"{current.text}\n{line}"
            for law in laws:
                if law not in current.amended_by:
                    current.amended_by.append(law)

    flush()
    for numeral, annex_lines in annexes:
        chunks.extend(_annex_chunks(doc_id, numeral, annex_lines, source_url, version))
    return chunks


def _dedupe_provisions(lines: list[str], rank: int = 1) -> list[str]:
    """Keep only the last occurrence of each § (rank 1) or inciso (rank 2) block.

    Plain-text copies sometimes show a whole block of old paragraphs followed by
    the rewritten block; the later wording is the one in force.
    """
    head: list[str] = []
    segments: list[tuple[str, list[str]]] = []
    for ln in lines:
        lab = _label(ln)
        if lab is not None and _rank(lab) == rank:
            segments.append((lab, [ln]))
        elif lab is not None and _rank(lab) < rank:
            # A shallower label ends the current scope; keep it in order.
            (segments[-1][1] if segments else head).append(ln)
        elif segments:
            segments[-1][1].append(ln)
        else:
            head.append(ln)
    last = {lab: i for i, (lab, _) in enumerate(segments)}
    out = _dedupe_provisions(head, rank + 1) if rank < 2 and head else list(head)
    for i, (lab, seg) in enumerate(segments):
        if last[lab] == i:
            out.extend(_dedupe_provisions(seg, rank + 1) if rank < 2 else seg)
    return out


def _split_long(chunk: Chunk, max_chars: int) -> list[Chunk]:
    """Split very long articles at line boundaries, repeating the caput."""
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
              part=i + 1, source_url=chunk.source_url, version=chunk.version, amended_by=chunk.amended_by,
              amends=chunk.amends, amends_article=chunk.amends_article)
        for i, p in enumerate(parts)
    ]


# ── files ──────────────────────────────────────────────────────────────────

def read_text(path: Path) -> str:
    """Planalto pages are often windows-1252; copied text is usually UTF-8."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "windows-1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_file(path: Path, doc_id: str, source_url: str = "", version: str = "") -> list[Chunk]:
    path = Path(path)
    content = read_text(path)
    is_html = path.suffix.lower() in {".htm", ".html"} or "<p" in content[:5000].lower()
    lines = html_to_lines(content) if is_html else text_to_lines(content)
    return parse_lines(lines, doc_id, source_url, version)
