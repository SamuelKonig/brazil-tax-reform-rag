import json
from pathlib import Path

import pytest

from taxrag.eval_retrieval import evaluate
from taxrag.retrieval import HybridRetriever, load_chunks
from taxrag.retrieval.hybrid import rrf
from taxrag.retrieval.references import find_references
from taxrag.retrieval.text import expand_query, fold, tokenize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_chunks())


def test_tokenize_folds_accents_and_keeps_codes():
    assert fold("Alíquota NÃO") == "aliquota nao"
    toks = tokenize("Alíquotas de 0,9% e NCM 1006.40.00")
    assert "0,9" in toks and "1006.40.00" in toks
    assert tokenize("alíquotas") == tokenize("aliquota")


def test_glossary_maps_plain_language_to_legal_terms():
    assert "devolucao" in expand_query("Como funciona o cashback?")
    assert "imposto seletivo" in expand_query("o que é o imposto do pecado")


def test_reference_parsing():
    ref = find_references("O que diz o art. 26-A, § 3º, da LC 214? E o anexo XVII?")
    assert ref["articles"] == ["26-A"] and ref["annexes"] == ["XVII"] and ref["docs"] == ["LC 214/2025"]
    assert find_references("artigo 125 do ADCT")["targets"] == ["Ato das Disposições Constitucionais Transitórias"]


def test_rrf_rewards_agreement():
    fused = rrf({"bm25": [1, 2, 3], "dense": [2, 4, 1]})
    assert fused[0][0] == 2


def test_exact_reference_comes_first(retriever):
    assert retriever.search("o que diz o art. 31 da LC 214?", k=3)[0].citation == "LC 214/2025, art. 31"
    hit = retriever.search("art. 125 do ADCT", k=1)[0]
    assert hit.citation.endswith("Ato das Disposições Constitucionais Transitórias, art. 125)")
    assert retriever.search("anexo XVII", k=1)[0].citation == "LC 214/2025, Anexo XVII"


def test_annex_is_retrievable_for_product_questions(retriever):
    cites = [h.citation for h in retriever.search("o arroz tem alíquota zero?", k=5)]
    assert "LC 214/2025, Anexo I" in cites


def test_lexical_baseline_does_not_regress(retriever):
    questions = [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    summary = evaluate(retriever, questions)["summary"]
    assert summary["hit@5"] >= 0.5, summary


def test_make_retriever_is_lexical_without_embeddings():
    from taxrag.retrieval import make_retriever

    r = make_retriever(load_chunks(), embeddings="none")
    assert r.dense is None
    assert r.search("art. 31 da LC 214", k=1)[0].citation == "LC 214/2025, art. 31"


def test_dense_index_caches_and_resumes(tmp_path):
    import numpy as np

    from taxrag.retrieval.dense import DenseIndex

    class FlakyEmbedder:
        name = "fake:emb"

        def __init__(self, fail_after=None):
            self.fail_after = fail_after
            self.calls = 0

        def embed(self, texts, is_query=False, on_batch=None):
            vecs = []
            for i, t in enumerate(texts):
                if self.fail_after is not None and self.calls >= self.fail_after:
                    raise RuntimeError("quota")
                self.calls += 1
                v = [float(len(t) % 7 + 1), float(i % 3 + 1)]
                vecs.append(v)
                if on_batch:
                    on_batch(i + 1, len(texts), [v])
            return np.asarray(vecs, dtype=np.float32)

    chunks = load_chunks()[:5]
    with pytest.raises(RuntimeError):
        DenseIndex(chunks, FlakyEmbedder(fail_after=3), cache_dir=tmp_path, verbose=False)
    assert len(list(tmp_path.glob("*.partial.jsonl"))) == 1  # 3 vectors kept
    resumed = FlakyEmbedder()
    idx = DenseIndex(chunks, resumed, cache_dir=tmp_path, verbose=False)
    assert resumed.calls == 2 and idx.vectors.shape == (5, 2)  # only the missing 2 embedded
    assert list(tmp_path.glob("*.npy")) and not list(tmp_path.glob("*.partial.jsonl"))
