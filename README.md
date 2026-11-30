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
  - annexes (product lists by NCM code, e.g. the zero-rated basic food basket) become their own chunks
- [x] **Corpus v1**: LC 214/2025 (all 544 articles minus 4 vetoed, 87 amended provisions of other laws, 23 annexes) and EC 132/2023: 876 chunks, with tests that check coverage
- [x] **Retrieval**: exact-reference lookup + BM25 + dense embeddings, fused with Reciprocal Rank Fusion
- [x] **Evaluation set v0**: 12 questions drawn from the most recurring public FAQ topics, including a trap question with no single answer in the law (in expert review)
- [ ] Dense retrieval results (`local:BAAI/bge-m3` and `openai:text-embedding-3-small`) and a cross-encoder reranker
- [ ] Answer generation with mandatory citations and "not found" behaviour, provider-agnostic (OpenAI / Anthropic)
- [ ] Corpus v2: NF-e technical notes and the author's SAP MM notes
- [ ] FastAPI service and a simple UI

## Retrieval design

```
query ──► reference parser ── "art. 31 da LC 214", "anexo I", "art. 125 do ADCT" ──► exact hits first
   │
   ├─► glossary expansion ("cashback" → "devolução personalizada") ──► BM25 ─┐
   │                                                                         ├─► RRF ─► prior ─► top-k
   └─► embeddings (bge-m3 local or OpenAI, optional) ───────────────────────┘
```

- **Exact references.** Embeddings are weak at "art. 26, § 3º", where the number is the meaning, so named provisions are looked up directly.
- **BM25 with Portuguese normalization.** Accents are folded, a light stemmer is applied, and NCM codes ("1006.40.00") and rates ("0,9") stay as single tokens. Section titles are weighted higher.
- **RRF** combines rankings without calibrating BM25 scores against cosine similarity.
- **Prior.** Provisions the reform inserts into unrelated laws (PIS/Cofins withholding, Simples tables) are ranked lower.

### Results (12 questions, hit = any supporting provision retrieved)

| Configuration | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 + references + prior (no glossary) | 0.00 | 0.25 | 0.42 | 0.50 | 0.14 |
| BM25 + glossary + references + prior | 0.25 | 0.42 | **0.58** | 0.67 | 0.35 |
| + dense embeddings | *to run* | | | | |

Lexical retrieval misses questions phrased differently from the law ("which taxes does the reform **create**" vs. "ficam **instituídos**"). That is the gap dense retrieval is meant to close. With only 12 questions the numbers are a smoke test, not a benchmark; the set will grow before any tuning.

## Project layout

```
src/taxrag/legal_parser.py   # legislation → citable chunks (articles, amendments, annexes)
src/taxrag/ingest.py         # builds data/processed/chunks.jsonl
src/taxrag/retrieval/        # text normalization, BM25, references, dense, hybrid (RRF)
src/taxrag/eval_retrieval.py # hit@k / MRR against eval/questions.jsonl
data/raw/                    # official texts (public domain), versioned
notes/                       # original domain notes on SAP procurement impact
eval/                        # expert-written question set
tests/                       # pytest, runs in CI
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m taxrag.ingest                 # rebuild the corpus from data/raw/
python -m taxrag.eval_retrieval         # lexical retrieval metrics

# dense retrieval (pick one)
pip install -e ".[local]"  && python -m taxrag.eval_retrieval --dense local:BAAI/bge-m3
pip install -e ".[openai]" && OPENAI_API_KEY=... python -m taxrag.eval_retrieval --dense openai:text-embedding-3-small
```

## Author

**Samuel Konig**: SAP S/4HANA MM consultant moving into AI engineering · [LinkedIn](https://www.linkedin.com/in/samuelkonig/)
