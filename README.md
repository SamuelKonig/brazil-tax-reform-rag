# 🇧🇷 Brazil Tax Reform RAG

**Work in progress.** A retrieval-augmented assistant that answers questions about Brazil's consumption tax reform (IBS, CBS and IS under EC 132/2023 and LC 214/2025) with article-level citations, and connects the legislation to what changes in SAP S/4HANA procurement.

> Not tax advice. Answers must always point to the provision they come from, and the assistant says so when the corpus does not support an answer.

## Why this project

Brazil is replacing PIS, COFINS, ICMS, ISS and part of IPI with a dual VAT (IBS + CBS), with a multi-year transition. Companies running SAP need to understand what the law says and how it affects tax codes, invoices (NF-e) and procurement flows. That takes legal precision and ERP knowledge, which is the combination this project is built around.

## Roadmap

- [x] **Legal parser**: Planalto pages (HTML or copied text) → article-level chunks with hierarchy (Livro › Título › Capítulo › Seção)
  - resolves superseded wording in plain-text copies using the "(Redação dada …)" notes, drops vetoed and revoked provisions
  - keeps amendment history as metadata (`amended_by: ["LC 227/2026"]`)
  - quoted amendments to other laws become their own citable chunks, e.g. *EC 132/2023, art. 1 (amending Constituição Federal, art. 156-A)*
  - long articles split with the caput repeated
- [x] **Corpus v1**: LC 214/2025 (all 544 articles minus 4 vetoed, plus 87 amended provisions of other laws) and EC 132/2023, 836 chunks in total, with tests that check coverage
- [ ] Corpus v2: NF-e technical notes and the author's SAP MM notes
- [ ] Hybrid retrieval: BM25 (exact references like "art. 26") + embeddings, with reranking
- [ ] Answer generation with mandatory citations and "not found" behaviour, provider-agnostic (OpenAI / Anthropic)
- [ ] Expert-written evaluation set: retrieval recall@k, faithfulness, citation accuracy
- [ ] FastAPI service and a simple UI

## Project layout

```
src/taxrag/legal_parser.py   # legislation → citable chunks
src/taxrag/ingest.py         # builds data/processed/chunks.jsonl
data/raw/                    # downloaded official texts (not committed)
notes/                       # original domain notes on SAP procurement impact
eval/                        # expert-written question set
tests/                       # pytest, runs in CI
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
# download sources as described in data/raw/README.md, then:
python -m taxrag.ingest
```

## Author

**Samuel Konig**: SAP S/4HANA MM consultant moving into AI engineering · [LinkedIn](https://www.linkedin.com/in/samuelkonig/)
