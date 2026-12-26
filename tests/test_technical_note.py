"""Technical note tests on a small PDF drawn here with the same traps as the real one:
struck-through rules, highlight boxes, a rule that crosses the page and a tag crossing its column."""

import pytest

pytest.importorskip("mcp")
pytest.importorskip("pdfplumber")
canvas = pytest.importorskip("reportlab.pdfgen.canvas")

from taxrag.mcp_server import SafeRetriever, create_server  # noqa: E402
from taxrag.note_library import NoteLibrary, NoteUnavailable  # noqa: E402
from taxrag.official_base import OfficialBase  # noqa: E402
from taxrag.retrieval import load_chunks  # noqa: E402
from taxrag.technical_note import join_lines, parse_pdf  # noqa: E402
from test_mcp_server import call  # noqa: E402

WIDTH, HEIGHT, SIZE = 800, 600, 8
RULES = [("Campo", 50), ("Modelo", 110), ("Regra de Validação", 150), ("Aplic.", 500), ("Msg", 540), ("Descrição Erro", 580)]
FIELDS = [("#", 50), ("ID", 90), ("Campo", 130), ("Descrição", 200), ("Ele", 380), ("Pai", 410), ("Tipo", 440),
          ("Ocor.", 470), ("Tam.", 510), ("Observação", 550)]


class Page:
    def __init__(self, c, title):
        self.c, self.y = c, HEIGHT - 30
        c.setFont("Helvetica", SIZE)
        for line in ("Nota Fiscal Eletrônica", "Reforma Tributária", "NT 2025.002-RTC", title):
            self.text(50, line)
            self.y -= 12

    def text(self, x, value, struck=False, yellow=False):
        width = self.c.stringWidth(value, "Helvetica", SIZE)
        if yellow:
            self.c.setFillColorRGB(1, 1, 0)
            self.c.rect(x, self.y - 2, width, SIZE + 1, stroke=0, fill=1)
        self.c.setFillColorRGB(*((0.9, 0, 0) if struck else (0, 0, 0)))
        self.c.drawString(x, self.y, value)
        if struck:
            self.c.rect(x, self.y + 2.5, width, 0.5, stroke=0, fill=1)
        return x + width

    def table(self, columns, rows):
        """rows: list of {column index: [line, ...]}; a line is a string or [(text, struck, yellow), ...]."""
        edges = [x - 2 for _, x in columns] + [WIDTH - 20]
        borders = [self.y + 9]
        for i, (name, x) in enumerate(columns):
            self.text(x, name)
        self.y -= 12
        borders.append(self.y + 9)
        for row in rows:
            top = self.y
            for col, lines in row.items():
                self.y = top
                for line in lines:
                    x = columns[col][1]
                    for part in ([(line, False, False)] if isinstance(line, str) else line):
                        x = self.text(x, *part)
                    self.y -= 10
            self.y = top - 10 * max(len(v) for v in row.values()) - 2
            borders.append(self.y + 9)
        for y in borders:
            self.c.line(edges[0], y, edges[-1], y)
        for x in edges:
            self.c.line(x, borders[0], x, borders[-1])
        self.y -= 14


def gone(text):
    return [(text, True, True)]


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    folder = tmp_path_factory.mktemp("NTs técnicas")
    path = folder / "NFe_NT_2025.002_v1.10_teste.pdf"
    c = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT))
    p = Page(c, "Grupo W03. Total da NF-e")
    p.table(FIELDS, [
        {0: ["355.4"], 1: ["W34"], 2: ["IBSCBSTot"], 3: ["Totais da NF-e"], 4: ["G"], 5: ["W01"], 6: ["-"], 7: ["0-1"], 8: ["-"]},
        {0: ["-x-"]},
        {0: ["355.5"], 1: ["W35"], 2: ["vBCIBSCBS"], 3: ["Valor total da BC"], 4: ["E"], 5: ["W34"], 6: ["N"], 7: ["0-1"],
         8: ["13v2"], 9: ["Primeira linha", "segunda linha"]},
        {0: ["***Grupo novo: Início"]},
    ])
    c.showPage()
    p = Page(c, "Grupo UB. Tributos")
    p.table(RULES, [
        {0: ["UB18-10"], 1: ["55/65"], 2: [[("Se a ", False, False), ("ano da ", True, True), ("data for maior:", False, True)],
                                         "- Informado vBCIBSCBS", "Exceção 1: não se aplica a tpOperGov=2-"],
         3: ["Obrig."], 4: ["1026"], 5: ["Rejeição: Alíquota", "inválida"]},
    ])
    c.showPage()
    p = Page(c, "")
    p.table(RULES, [
        {2: ["Recebimento.", [("Exceção 2: aceita ", False, False), ("até 28/02/2027", False, True), (".", False, False)]]},
        {0: [gone("UB63-10")], 1: [gone("55")], 2: [gone("Se informado gDevTrib:")], 3: [gone("Obrig.")], 4: [gone("1189")]},
        {0: ["5E17-90"], 1: ["55"], 2: ["Regra de banco de dados"], 3: ["Facult."], 4: ["1300"], 5: ["Rejeição: X"]},
        {0: ["*** Monofasia"], 2: ["continua o título"]},
    ])
    c.save()
    return path


@pytest.fixture(scope="module")
def items(pdf):
    return {i.ref: i for i in parse_pdf(pdf)}


def test_rule_crosses_the_page_and_ignores_highlights(items):
    rule = items["UB18-10"]
    assert rule.page == 2 and rule.section == "Grupo UB. Tributos"
    assert rule.data["text"] == ("Se a data for maior:\n- Informado vBCIBSCBS\n"
                                 "Exceção 1: não se aplica a tpOperGov=2-Recebimento.\nExceção 2: aceita até 28/02/2027.")
    assert rule.data["message"] == "1026" and rule.data["error"] == "Rejeição: Alíquota inválida"
    assert not rule.removed and rule.removed_text == "ano da"


def test_struck_rule_is_removed(items):
    rule = items["UB63-10"]
    assert rule.removed and rule.data == {} and "gDevTrib" in rule.removed_text


def test_codes_starting_with_a_digit(items):
    assert items["5E17-90"].data["applies"] == "Facult."
    assert items["5E17-90"].data["text"] == "Regra de banco de dados"  # the title row below is not part of it


def test_field(items):
    field = items["W35"]
    assert field.data["tag"] == "vBCIBSCBS" and field.data["parent"] == "W34"
    assert field.data["notes"] == "Primeira linha segunda linha"  # the separator row is not part of it


def test_join_lines():
    assert join_lines(["Se tpOperGov=2-", "Recebimento do", "pagamento:", "- item", "Exceção 1: x"]) == (
        "Se tpOperGov=2-Recebimento do pagamento:\n- item\nExceção 1: x")


@pytest.fixture
def library(pdf, tmp_path):
    return NoteLibrary(pdf.parent, cache_dir=tmp_path)


def test_lookup_path_and_cache(library, pdf, tmp_path):
    note, warnings = library.get("2025.002")
    assert warnings == [] and note.version == "1.10"
    assert [i.ref for i in note.lookup("regra ub18-10")] == ["UB18-10"]
    assert [i.ref for i in note.lookup("rejeição 1026")] == ["UB18-10"]
    assert [i.ref for i in note.lookup("W35")] == [i.ref for i in note.lookup("vbcibscbs")] == ["W35"]
    assert note.path(note.lookup("W35")[0]) == "W01 > W34 IBSCBSTot > W35 vBCIBSCBS"
    assert note.rules_about("vBCIBSCBS") == ["UB18-10"]
    assert note.search("banco de dados", kind="rule")[0].ref == "5E17-90"

    def never(_):
        raise AssertionError("should come from the cache")

    again = NoteLibrary(pdf.parent, cache_dir=tmp_path, parse=never)
    assert len(again.get("2025.002")[0].items) == len(note.items)


def test_new_version_and_failure(pdf, tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "NT_2025.002_v1.9.pdf").write_bytes(b"old")
    (folder / "NFe_NT_2025.002_v1.10_x (1).pdf").write_bytes(pdf.read_bytes())
    lib = NoteLibrary(folder, cache_dir=tmp_path)
    assert lib.get("2025.002")[0].version == "1.10"  # 1.10 is newer than 1.9
    (folder / "NFe_NT_2025.002_v1.11_x.pdf").write_bytes(b"not a pdf")
    note, warnings = lib.get("2025.002")
    assert note.version == "1.10" and "v1.11 could not be read" in warnings[0]
    with pytest.raises(NoteUnavailable, match="not indexed yet"):
        lib.get("2099.001")
    with pytest.raises(NoteUnavailable, match="TECH_NOTES_DIR"):
        NoteLibrary("").get("2025.002")


def test_tools(library, tmp_path):
    from test_official_base import AGENDA, CATALOG, DATA, write

    data = {**DATA, "notas_tecnicas": {"NT 2025.002": {"titulo": "x", "versao": "1.11"}}}
    for name, content in (("dados-publicos.json", data), ("agenda.json", AGENDA), ("catalogo-notas-sap.json", CATALOG)):
        write(tmp_path, name, content)
    server = create_server(SafeRetriever(load_chunks()), base=OfficialBase(tmp_path), library=library)
    out = call(server, "get_note_item", reference="UB63-10").structured_content
    assert out["items"][0]["status"] == "removed" and out["items"][0]["citation"] == "NT 2025.002 v1.10, regra UB63-10, p. 3"
    assert "lists v1.11" in out["warnings"][0]
    out = call(server, "get_note_item", reference="vBCIBSCBS").structured_content
    assert out["items"][0]["path"].startswith("W01 > W34") and out["rules_that_mention"] == {"vBCIBSCBS": ["UB18-10"]}
    assert call(server, "get_note_item", reference="ZZ99-10").structured_content["note"].startswith("Not in this note")
    assert call(server, "search_note", query="devolução gDevTrib").structured_content["results"][0]["ref"] == "UB63-10"
    assert call(create_server(SafeRetriever(load_chunks())), "search_note", query="xyz").is_error
