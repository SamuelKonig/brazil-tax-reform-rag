"""Official base tests with a small invented base (the real files are not in the repository)."""

import json
import os
from datetime import date

import pytest

pytest.importorskip("mcp")

from taxrag.mcp_server import SafeRetriever, create_server  # noqa: E402
from taxrag.official_base import BaseUnavailable, OfficialBase  # noqa: E402
from taxrag.retrieval import load_chunks  # noqa: E402
from test_mcp_server import call  # noqa: E402

DATA = {
    "posicao": "2030-01-10",
    "notas_tecnicas": {
        "NT 2030.002": {"titulo": "Leiaute de teste", "versao": "1.2", "anterior": "1.1", "link": "https://example.com/nt",
                        "etapas": [{"producao": "2030-02-01", "escopo": "campo vTeste"}]},
        "NFS-e NT 009": {"titulo": "NFS-e de teste", "versao": "1.0"},
    },
    "informes_tecnicos": {"IT 2030.002": {"titulo": "Tabela de teste", "versao": "1.0"}},
    "atos": {"ATC RFB/CGIBS nº 15": {"objeto": "Aprova o DANFSe"},
             "Ato Conjunto RFB/CGIBS nº 15": {"objeto": "Recolhimento em duas parcelas"},
             "Ato Conjunto RFB/CGIBS nº 5": {"objeto": "Outro assunto"}},
    "stf": {"ADI 9001": {"relator": "Fulana", "pedido": "Adiar a etapa", "decisoes": {"2030-01-05": "Liminar negada"}}},
    "projetos_de_lei": {"PLP 45/2030": {"ementa": "Altera créditos"}},
    "secao_futura": {"X": 1},
    "notas_sap": {"3900001": {"titulo": "CBS in RVABRA", "versao": 2, "na_nota_lider": True}},
}
AGENDA = {"posicao": "2030-01-10", "itens": [
    {"data": "2030-02-01", "tipo": "NT – produção", "item": "NT 2030.002 v1.2 – Leiaute", "status": "Previsto",
     "acao": "Atualizar o emissor", "links": [{"t": "NT", "u": "https://example.com/nt"}], "sap": {"c": "com", "n": "3900001"}},
    {"data": "2030-01-20", "tipo": "Marco legal", "item": "Prazo do Simples", "status": "", "links": []},
    {"data": "2030-03-01", "tipo": "Marco legal", "item": "Ato Conjunto RFB/CGIBS nº 16 (15/12) – outro tema", "links": []},
    {"data": "2030-03-02", "tipo": "Marco legal", "item": "Atos Conjuntos RFB/CGIBS nº 24 a 27", "links": []},
    {"data": "", "tipo": "Sem data", "item": "Item sem data", "status": "", "links": []},
]}
CATALOG = {"posicao": "2030-01-10", "notas": [
    {"n": "3900001", "c": "FI-LOC-SD-BR", "a": "SD", "t": "CBS em vendas", "g": "SD · vendas"},
    {"n": "3900002", "c": "FI-LOC-MM-BR", "a": "MM", "t": "IBS in TAXBRA", "g": "MM · compras"},
]}


TOPICS = {"posicao": "2030-01-10", "secoes": [
    {"id": "nt-2030-002", "titulo": "NT 2030.002 explicada", "tags": [], "texto": "Resumo do leiaute. " * 200}]}


def write(folder, name, content, stamp=None):
    path = folder / name
    path.write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False), encoding="utf-8")
    if stamp:
        os.utime(path, (stamp, stamp))


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "00 Base oficial – Tributária"  # spaces and accents, as in the real folder
    path.mkdir()
    for name, content in (("dados-publicos.json", DATA), ("agenda.json", AGENDA), ("catalogo-notas-sap.json", CATALOG),
                          ("conhecimento.json", TOPICS)):
        write(path, name, content)
    return path


@pytest.fixture
def base(folder):
    b = OfficialBase(folder)
    b.refresh()
    return b


@pytest.mark.parametrize("reference, expected", [
    ("NT 2030.002", ["NT 2030.002", "nt-2030-002"]),
    ("Nota Técnica 2030.002", ["NT 2030.002", "nt-2030-002"]),
    ("nt-2030-002", ["nt-2030-002"]),
    ("ADI 9001", ["ADI 9001"]),
    ("PLP 45", ["PLP 45/2030"]),
    ("IT 2030.002", ["IT 2030.002"]),
    ("Ato Conjunto nº 15", ["Ato Conjunto RFB/CGIBS nº 15"]),
    ("Ato Técnico Conjunto nº 15", ["ATC RFB/CGIBS nº 15"]),
    ("ato conjunto 5", ["Ato Conjunto RFB/CGIBS nº 5"]),
    ("NFS-e NT 9", ["NFS-e NT 009"]),
    ("nota SAP 3900002", ["3900002"]),
    ("Ato Conjunto nº 99", []),
    ("reforma", []),
])
def test_lookup(base, reference, expected):
    assert [r.ref for r in base.lookup(reference)[0]] == expected


def test_lookup_brings_the_agenda(base):
    assert [r.ref for r in base.lookup("NT 2030.002")[1]] == ["NT 2030.002 v1.2 – Leiaute"]
    assert [r.ref for r in base.lookup("3900001")[1]] == ["NT 2030.002 v1.2 – Leiaute"]


def test_dates_and_ranges_in_agenda_titles(base):
    assert base.lookup("Ato Conjunto nº 15")[1] == []  # "(15/12)" is a date
    assert [r.ref for r in base.lookup("Ato Conjunto nº 26")[1]] == ["Atos Conjuntos RFB/CGIBS nº 24 a 27"]


def test_sap_note_merges_catalogue_and_version(base):
    note = base.lookup("3900001")[0][0].to_dict()
    assert note["versao"] == 2 and note["area"] == "SD · vendas" and note["assunto"] == "CBS em vendas" and note["link"].endswith("/3900001")


def test_search_and_kind_filter(base):
    assert base.search("RVABRA", kind="sap_note")[0].ref == "3900001"
    assert base.search("vTeste")[0].ref == "NT 2030.002"
    assert all(r.kind == "act" for r in base.search("recolhimento parcelas", kind="act"))


def test_deadlines_are_sorted_and_bounded(base):
    found = base.deadlines(date(2030, 1, 20), date(2030, 2, 1))
    assert [r.data["data"] for r in found] == ["2030-01-20", "2030-02-01"]
    assert [r.ref for r in base.deadlines(date(2030, 1, 1), date(2030, 12, 31), "simples")] == ["Prazo do Simples"]


def test_reload_and_last_good_version(folder, base):
    write(folder, "agenda.json", {**AGENDA, "posicao": "2030-01-11"}, stamp=2_000_000_000)
    base.refresh()
    assert base.dates["agenda"] == "2030-01-11"
    assert any("different dates" in w for w in base.status(date(2030, 1, 11))["warnings"])

    write(folder, "agenda.json", '{"posicao": "2030-01-1', stamp=2_000_000_100)  # half-synced
    base.refresh()
    assert "last good version" in base.warning and base.lookup("NT 2030.002")[0]
    (folder / "agenda.json").unlink()  # being replaced
    base.refresh()
    assert "last good version" in base.warning
    write(folder, "agenda.json", AGENDA, stamp=2_000_000_200)
    base.refresh()
    assert base.status(date(2030, 1, 10))["warnings"] == []


def test_names_given_by_drive_for_desktop(folder, base):
    (folder / "agenda.json").rename(folder / "agenda (1).json")
    write(folder, "agenda (antigo 2030-01-09 16h).json", {**AGENDA, "posicao": "2030-01-09"}, stamp=2_100_000_000)
    base.refresh()
    assert base.warning == "" and base.dates["agenda"] == "2030-01-10"  # archived names are ignored
    write(folder, "agenda.json", {**AGENDA, "posicao": "2030-01-12"}, stamp=2_000_000_000)
    base.refresh()
    assert base.dates["agenda"] == "2030-01-12"  # the newest wins


def test_topics_are_optional_and_shortened_in_search(folder, base):
    topic = base.search("resumo do leiaute", kind="topic")[0]
    assert len(topic.to_dict(max_text=100)["texto"]) < 200 < len(topic.to_dict()["texto"])
    (folder / "conhecimento.json").unlink()
    base.refresh()
    assert base.warning == "" and not any(r.kind == "topic" for r in base.records)


def test_stale_base_is_flagged(base):
    assert base.status(date(2030, 1, 12))["warnings"] == []
    assert "10 days old" in base.status(date(2030, 1, 20))["warnings"][0]


def test_missing_folder(tmp_path):
    with pytest.raises(BaseUnavailable, match="OFFICIAL_BASE_DIR"):
        OfficialBase("").refresh()
    with pytest.raises(BaseUnavailable, match="Could not read"):
        OfficialBase(tmp_path / "nope").refresh()


def test_tools(folder):
    retriever = SafeRetriever(load_chunks())
    server = create_server(retriever, base=OfficialBase(folder))
    item = call(server, "get_official_item", reference="NT 2030.002").structured_content
    assert item["base_date"] == "2030-01-10" and item["documents"][0]["versao"] == "1.2" and item["agenda_total"] == 1
    dates = call(server, "list_deadlines", start="2030-01-01", end="2030-01-31").structured_content
    assert dates["total"] == 1 and dates["deadlines"][0]["date"] == "2030-01-20"
    assert call(server, "list_deadlines", start="2030-02-01", end="2030-01-01").is_error
    found = call(server, "search_official_base", query="TAXBRA", kind="sap_note").structured_content
    assert found["results"][0]["ref"] == "3900002"
    off = call(create_server(retriever), "search_official_base", query="TAXBRA")
    assert off.is_error and "OFFICIAL_BASE_DIR" in off.content[0].text
