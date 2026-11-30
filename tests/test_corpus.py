"""Sanity checks on the committed official texts."""

from pathlib import Path

import pytest

from taxrag.legal_parser import parse_file

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="module")
def ec132():
    return parse_file(RAW / "emc132.txt", "EC 132/2023")


@pytest.fixture(scope="module")
def lc214():
    return parse_file(RAW / "lcp214.txt", "LC 214/2025")


def test_ec132_has_its_23_articles(ec132):
    assert {c.article for c in ec132 if not c.amends_article} == {str(i) for i in range(1, 24)}


def test_ec132_constitutional_amendments_are_cited(ec132):
    citations = {c.citation for c in ec132}
    assert "EC 132/2023, art. 1 (amending Constituição Federal, art. 156-A)" in citations


def test_lc214_covers_all_articles_except_vetoed(lc214):
    main = {c.article for c in lc214 if not c.amends_article}
    numbered = {a for a in main if a.isdigit()}
    vetoed = {"334", "494", "495", "536"}
    assert numbered == {str(i) for i in range(1, 545)} - vetoed


def test_lc214_unique_ids_and_no_amendment_notes(lc214):
    ids = [c.chunk_id for c in lc214]
    assert len(ids) == len(set(ids))
    assert not any("Redação dada" in c.text for c in lc214)


def test_lc214_split_payment_article(lc214):
    art31 = next(c for c in lc214 if c.chunk_id == "LC 214/2025:art31")
    assert "split payment" in art31.text
    assert "compreenderão a vinculação" not in art31.text  # superseded wording removed
    assert "LC 227/2026" in art31.amended_by


def test_lc214_annexes(lc214):
    annexes = {c.annex for c in lc214 if c.annex}
    assert len(annexes) == 23
    annex1 = [c for c in lc214 if c.annex == "I"]
    assert any("Arroz" in c.text for c in annex1)
    art544 = next(c for c in lc214 if c.article == "544" and not c.amends_article)
    assert "ANEXO" not in art544.text
