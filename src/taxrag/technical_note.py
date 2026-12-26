"""Parser for the NF-e technical notes (NT) published as PDF.

The useful content sits in two kinds of table that run over many pages:

* validation rules:  Campo | Modelo | Regra de Validação | Aplic. | Msg | Descrição Erro
* layout fields:     # | ID | Campo | Descrição | Ele | Pai | Tipo | Ocor. | Tam. | Observação

Two things make a plain text extraction wrong:

* Deleted text stays in the document, struck through. A removed rule would read as valid.
  The strike is not a text attribute: it is a thin rectangle drawn across the letters, so it
  is detected by position. Struck text is kept apart, in `removed_text`.
* Highlight boxes split table cells. Text is therefore read by the column positions given by
  the header row, not by the cells a table extractor finds.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from pathlib import Path

PARSER_VERSION = 1

RULE_CODE = re.compile(r"\d{0,2}[A-Z]{1,2}\d*[a-z]{0,2}(?:\.\d+)?[a-z]?-\d+[a-z]?")
HEADING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?\s+[A-ZÀ-Ú]|Grupo (?:\d{1,2}[A-Z]?|[A-Z]{1,3}\d*)\.|Anexo [IVX\d]+)")
FIELD_REF = re.compile(r"[A-Z]{1,3}\d+[a-z]{0,2}|\d+[a-z]?(?:\.[a-z]?\d+[a-z]{0,2}\d*)?")  # "W35", "355.29a", "29.y1"
SEPARATOR = re.compile(r"-x-|--|\*\*\*|\.\.\.|…")  # title rows: "*** Tributação Monofásica: Fim"
SPILL = re.compile(r"([A-Z]{1,3}\d+[a-z]?) ([a-z]{1,2})")  # "VC04 i" + "ndRefPerda": a long tag crossing the border
NEW_LINE = re.compile(r"^(?:[-–•*]|Exceção|Exceções|Observação|Observações|Obs\b|Nota\b|ou\b|e\b|\(NT|\(?[a-z\d]{1,2}\)\s)")
PAGE_FOOTER = re.compile(r"^Página \d+ / \d+$")

RULE_COLUMNS = {"campo": "code", "modelo": "model", "regra de validacao": "text",
                "aplic.": "applies", "msg": "message", "descricao erro": "error"}
FIELD_COLUMNS = {"#": "number", "id": "id", "campo": "tag", "descricao": "description", "ele": "element", "pai": "parent",
                 "tipo": "type", "ocor.": "occurs", "tam.": "size", "observacao": "notes",
                 "descricao/observacao": "notes", "descricao/observacoes": "notes"}


@dataclass
class Item:
    kind: str  # rule | field | text
    ref: str  # rule code, field id or "p. N"
    page: int
    section: str = ""
    data: dict[str, str] = field(default_factory=dict)
    removed: bool = False  # the whole item is struck through
    removed_text: str = ""  # struck text: no longer valid

    def to_dict(self) -> dict:
        return asdict(self)


def _norm(text: str) -> str:
    from .retrieval.text import fold

    return re.sub(r"\s*/\s*", "/", " ".join(fold(text or "").split()))


def join_lines(lines: list[str]) -> str:
    """Undo the line wrapping, keeping one line per bullet, exception or remark."""
    out: list[str] = []
    for line in (ln.strip() for ln in lines):
        if not line:
            continue
        if not out or NEW_LINE.match(line):
            out.append(line)
        elif out[-1].endswith("-") and not out[-1].endswith(" -"):
            out[-1] += line
        else:
            out[-1] += " " + line
    return "\n".join(out)


def strike_filter(page):
    """Function telling whether a character has a line drawn across its middle."""
    bars = sorted(
        (r["top"], r["bottom"], r["x0"], r["x1"])
        for r in [*page.rects, *page.lines]
        if r["bottom"] - r["top"] < 1.5 and r["x1"] - r["x0"] > 1
    )
    tops = [b[0] for b in bars]

    def struck(obj) -> bool:
        if obj.get("object_type") != "char":
            return False
        height = obj["bottom"] - obj["top"]
        low, high = obj["top"] + 0.35 * height, obj["top"] + 0.80 * height
        middle = (obj["x0"] + obj["x1"]) / 2
        i = bisect_right(tops, high) - 1
        while i >= 0 and tops[i] >= low:
            if bars[i][2] - 0.5 <= middle <= bars[i][3] + 0.5:
                return True
            i -= 1
        return False

    return struck


def _header(table, page) -> tuple[str, list[tuple[str, float]]] | None:
    """(kind, [(column, x0)]) when the first row is one of the known headers."""
    cells = [c for c in table.rows[0].cells if c]
    labels = []
    for cell in cells:
        text = _norm(" ".join(t for _, t in _lines(page, cell)))
        if text:
            labels.append((text, cell[0]))
    names = [t for t, _ in labels]
    if names[:3] == ["campo", "modelo", "regra de validacao"]:
        columns, kind = RULE_COLUMNS, "rule"
    elif names[:1] == ["#"] and "pai" in names:
        columns, kind = FIELD_COLUMNS, "field"
    else:
        return None
    unknown = [t for t in names if t not in columns]
    if unknown:
        raise ValueError(f"page {page.page_number}: unknown columns {unknown}")
    return kind, [(columns[t], x) for t, x in labels]


def _lines(page, box) -> list[tuple[float, str]]:
    x0, top, x1, bottom = box
    if x1 - x0 < 1 or bottom - top < 1:
        return []
    # by character centre, so letters touching a border are not cut or repeated
    area = page.filter(lambda o: o.get("object_type") != "char" or (
        x0 <= (o["x0"] + o["x1"]) / 2 < x1 and top <= (o["top"] + o["bottom"]) / 2 < bottom))
    return [(ln["top"], ln["text"]) for ln in area.extract_text_lines(return_chars=False, y_tolerance=2)]


def _read_table(kind, columns, box, page, kept, dropped, section, items: list[Item]) -> None:
    x0, top, x1, bottom = box
    bounds = [(name, x, columns[i + 1][1] if i + 1 < len(columns) else x1 + 1) for i, (name, x) in enumerate(columns)]
    read = {
        state: {name: _lines(src, (a, top, b, bottom)) for name, a, b in bounds}
        for state, src in (("kept", kept), ("dropped", dropped))
    }
    first = columns[0][0]
    starts: list[tuple[float, str | None, bool]] = []  # (y, reference, struck)
    for state, struck in (("kept", False), ("dropped", True)):
        for y, text in read[state][first]:
            ref = text.replace(" ", "")
            if (RULE_CODE if kind == "rule" else FIELD_REF).fullmatch(ref):
                starts.append((y, ref, struck))
            elif SEPARATOR.match(ref):
                starts.append((y, None, struck))
    if kind == "rule":  # title rows may also start in the text column: "-- cClassTrib x tpNFCredito"
        starts += [(y, None, False) for y, text in read["kept"]["text"] if text.startswith("-- ")]
    starts.sort(key=lambda s: s[0])

    def between(state: str, name: str, low: float, high: float) -> list[str]:
        return [t for y, t in read[state][name] if low <= y < high]

    edges = [y - 3 for y, _, _ in starts] + [float("inf")]
    # lines above the first reference continue the last item of the previous page
    spans = [(float("-inf"), edges[0], None), *((edges[i], edges[i + 1], s) for i, s in enumerate(starts))]
    for low, high, start in spans:
        values = {name: between("kept", name, low, high) for name, _, _ in bounds if name != first}
        gone = [t for name, _, _ in bounds if name != first for t in between("dropped", name, low, high)]
        if start is None:
            tables = [i for i in items if i.kind != "text"]
            previous = tables[-1] if tables and tables[-1].kind == kind else None
            if previous is None or not (any(values.values()) or gone):
                continue
            for name, lines in values.items():
                previous.data[name] = previous.data.get(name, []) + lines
            previous.removed_text = join_lines([previous.removed_text, *gone])
            continue
        _, ref, struck = start
        if ref is None:
            continue
        items.append(Item(kind, ref, page.page_number, section, values, struck, join_lines(gone)))


def parse_pdf(path: str | Path) -> list[Item]:
    import pdfplumber  # optional dependency: pip install -e ".[pdf]"

    items: list[Item] = []
    section = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            struck = strike_filter(page)
            kept = page.filter(lambda o: not struck(o))
            dropped = page.filter(lambda o: o.get("object_type") != "char" or struck(o))
            known = []
            for table in page.find_tables():
                header = _header(table, page)
                if header:
                    known.append((table, header))
            known.sort(key=lambda t: t[0].bbox[1])

            boxes = [t.bbox for t, _ in known]
            outside = kept.filter(lambda o: o.get("object_type") != "char" or not any(
                b[0] <= (o["x0"] + o["x1"]) / 2 <= b[2] and b[1] <= (o["top"] + o["bottom"]) / 2 <= b[3] for b in boxes))
            free = [(ln["top"], ln["text"]) for ln in outside.extract_text_lines(return_chars=False)]

            text_lines = []
            events = [(y, "line", t) for y, t in free] + [(t.bbox[1], "table", (t, h)) for t, h in known]
            for _, what, value in sorted(events, key=lambda e: e[0]):
                if what == "line":
                    if PAGE_FOOTER.match(value):
                        continue
                    if HEADING.match(value) and "...." not in value:
                        section = value
                    text_lines.append(value)
                else:
                    table, (kind, columns) = value
                    head = max(c[3] for c in table.rows[0].cells if c)
                    box = (table.bbox[0], head, table.bbox[2], table.bbox[3])
                    _read_table(kind, columns, box, page, kept, dropped, section, items)
            body = text_lines[3:]  # the first three lines are the running header
            if body:
                items.append(Item("text", f"p. {page.page_number}", page.page_number, section, {"text": body}))
            page.close()

    for item in items:
        if item.kind == "field" and item.data.get("id"):  # "355.5 | W35 | vBCIBSCBS": known by its id
            item.data["number"], item.ref = [item.ref], " ".join(item.data.pop("id"))
            if spill := SPILL.fullmatch(item.ref):
                item.ref = spill[1]
                item.data["tag"] = [spill[2] + "".join(item.data.get("tag", []))]
        item.data = {k: "\n".join(v) if item.kind == "text" else join_lines(v) for k, v in item.data.items()}
        item.data = {k: v for k, v in item.data.items() if v and v not in {"-", "-x-"}}
    return items
