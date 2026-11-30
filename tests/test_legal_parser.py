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


# ── plain-text copies from planalto.gov.br ─────────────────────────────────

PLAIN = """LIVRO I
DO IMPOSTO DE EXEMPLO
CAPÍTULO I
DISPOSIÇÕES GERAIS
Art. 1º Texto do caput.
§ 1º Redação antiga do parágrafo.
I - inciso antigo;
II - outro inciso antigo.
§ 1º Redação nova do parágrafo.     (Redação dada pela Lei Complementar nº 227, de 2026)
I - inciso novo.     (Incluído pela Lei Complementar nº 227, de 2026)
§ 2º (Revogado).      (Redação dada pela Lei Complementar nº 227, de 2026)
§ 3º Parágrafo mantido.
Art. 2º Redação antiga do artigo inteiro.
Parágrafo único. Parágrafo antigo.
Art. 2º Redação nova do artigo inteiro.     (Redação dada pela Lei Complementar nº 227, de 2026)
Art. 3º (VETADO).       Produção de efeitos
Art. 4º A Lei nº 5.172, de 25 de outubro de 1966, passa a vigorar com as seguintes alterações:
“Art. 9º ..............................................................
§ 3º Novo parágrafo da lei alterada.” (NR)
“Art. 44. Novo artigo da lei alterada.”
Art. 5º Último artigo.
"""


def plain_chunks():
    from taxrag.legal_parser import text_to_lines

    return parse_lines(text_to_lines(PLAIN), doc_id="LC 1/2026")


def by_id():
    return {c.chunk_id: c for c in plain_chunks()}


def test_plain_text_keeps_only_wording_in_force():
    art1 = by_id()["LC 1/2026:art1"]
    assert "Redação nova do parágrafo" in art1.text
    assert "antig" not in art1.text  # old § 1º and its old incisos removed
    assert "I - inciso novo." in art1.text
    assert "§ 2º" not in art1.text  # revoked
    assert "§ 3º Parágrafo mantido." in art1.text
    assert "Redação dada" not in art1.text
    assert art1.amended_by == ["LC 227/2026"]


def test_rewritten_article_replaces_old_one():
    art2 = by_id()["LC 1/2026:art2"]
    assert art2.text == "Art. 2º Redação nova do artigo inteiro."


def test_vetoed_article_is_dropped():
    assert "LC 1/2026:art3" not in by_id()


def test_quoted_amendments_become_citable_chunks():
    chunks = by_id()
    nested = chunks["LC 1/2026:art4>art44"]
    assert nested.citation == "LC 1/2026, art. 4 (amending Lei nº 5.172, de 25 de outubro de 1966, art. 44)"
    assert "LC 1/2026:art4>art9" in chunks
    assert "LC 1/2026:art5" in chunks


def test_unquoted_article_inside_amendment_block():
    lines = [
        "Art. 1º A Constituição Federal passa a vigorar com as seguintes alterações:",
        '"Seção V-A',
        "Do Imposto Compartilhado",
        "Art. 156-A. Lei complementar instituirá imposto.",
        "Art. 2º Segundo artigo da emenda.",
    ]
    ids = [c.chunk_id for c in parse_lines(lines, doc_id="EC 1/2023")]
    assert ids == ["EC 1/2023:art1", "EC 1/2023:art1>art156-A", "EC 1/2023:art2"]


def test_annexes_become_their_own_chunks_and_signatures_are_dropped():
    lines = [
        "Art. 1º Ficam reduzidas a zero as alíquotas dos produtos do Anexo I.",
        "Art. 2º Esta Lei entra em vigor na data de sua publicação.",
        "Brasília, 16 de janeiro de 2025; 204º da Independência.",
        "FULANO DE TAL",
        "ANEXO I",
        "PRODUTOS COM ALÍQUOTA ZERO",
        "1",
        "Arroz do código 1006.40.00 da NCM/SH",
        "ANEXO II",
        "OUTRA TABELA",
        "(Lei Complementar nº 123, de 2006)",
        "ANEXO I",  # nested annex of another law: content, not a new top-level annex
        "Faixa 1",
    ]
    chunks = {c.chunk_id: c for c in parse_lines(lines, doc_id="LC 9/2025")}
    assert chunks["LC 9/2025:art2"].text == "Art. 2º Esta Lei entra em vigor na data de sua publicação."
    annex1 = chunks["LC 9/2025:anexoI"]
    assert annex1.citation == "LC 9/2025, Anexo I"
    assert "1 - Arroz do código 1006.40.00" in annex1.text
    annex2 = chunks["LC 9/2025:anexoII"]
    assert "ANEXO I\nFaixa 1" in annex2.text
    assert not any("FULANO" in c.text for c in chunks.values())
