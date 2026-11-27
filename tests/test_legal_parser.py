from pathlib import Path

from taxrag.legal_parser import Chunk, parse_file, parse_lines

FIXTURE = Path(__file__).parent / "fixtures" / "sample_law.html"


def chunks():
    return parse_file(FIXTURE, doc_id="LC-EXEMPLO", source_url="https://example.org", version="2025-01-16")


def test_one_chunk_per_article():
    assert [c.article for c in chunks()] == ["1", "2", "10", "10-A"]


def test_paragraphs_stay_with_their_article():
    art2 = chunks()[1]
    assert "§ 1º Considera-se operação" in art2.text
    assert "II - segundo inciso." in art2.text


def test_revoked_text_is_dropped():
    assert all("revogado" not in c.text for c in chunks())
    assert "§ 2º" not in chunks()[1].text  # empty label left behind is removed too


def test_hierarchy_is_tracked_and_reset():
    art1, _, art10, _ = chunks()
    assert art1.hierarchy["capitulo"] == "CAPÍTULO I - DISPOSIÇÕES PRELIMINARES"
    assert "secao" not in art1.hierarchy
    assert art10.hierarchy["capitulo"] == "CAPÍTULO II - DA BASE DE CÁLCULO"
    assert art10.hierarchy["secao"] == "Seção I - Disposições Gerais"
    assert art10.hierarchy["livro"] == "LIVRO I - DO IMPOSTO DE EXEMPLO"


def test_citation_and_metadata():
    c = chunks()[3]
    assert c.citation == "LC-EXEMPLO, art. 10-A"
    assert c.chunk_id == "LC-EXEMPLO:art10-A"
    assert c.version == "2025-01-16"


def test_long_article_is_split_with_caput_repeated():
    lines = ["Art. 5º Caput do artigo longo."] + [f"{i} - inciso {'x' * 80}" for i in range(60)]
    parts = parse_lines(lines, doc_id="LC", max_chars=1000)
    assert len(parts) > 1
    assert all(p.article == "5" for p in parts)
    assert [p.part for p in parts] == list(range(1, len(parts) + 1))
    assert all(p.text.startswith("Art. 5º Caput") for p in parts)


def test_older_ordinal_style():
    parsed = parse_lines(["Art. 1o Texto antigo.", "Art. 1.001. Artigo com milhar."], doc_id="L")
    assert [c.article for c in parsed] == ["1", "1001"]


def test_chunk_dict_roundtrip():
    d = chunks()[0].to_dict()
    assert d["citation"] == "LC-EXEMPLO, art. 1"
    assert isinstance(Chunk(**{k: d[k] for k in ("doc_id", "article", "text")}), Chunk)
