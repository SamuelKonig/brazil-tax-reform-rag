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
- [x] **Answer generation** with mandatory citations, citation validation in code and "partial" / "not found" behaviour, provider-agnostic (Gemini / OpenAI / Anthropic)
- [x] **Answer evaluation**: answered rate, citation validity and hit, correctness and groundedness (LLM judge), trap handling
- [ ] First results with Gemini (free tier), dense retrieval and a cross-encoder reranker
- [ ] Corpus v2: NF-e technical notes and the author's SAP MM notes
- [x] **MCP server**: search, exact lookup and cited answers as tools for any MCP client
- [x] **Official base**: technical notes, acts, SAP Notes and deadlines kept up to date by a separate monitoring agent
- [x] **Technical notes**: validation rules and fields of NT 2025.002 read from the official PDF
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

## Answering

```
question ─► retriever (top 6) ─► [S1] LC 214/2025, art. 343 …  ─► LLM ─► {"status", "answer", "sources": ["S1"]}
                                  [S2] LC 214/2025, art. 346 …                       │
                                                                     citation check in code
                                                                     (invented ids dropped,
                                                                      uncited answers rejected)
```

The model sees only numbered provisions and must cite them. Three statuses (`answered`, `partial`,
`not_found`) let it say what the law does *not* settle. That is the point of the trap question q012,
the "standard rate" the press quotes but the law does not fix.

```bash
python -m taxrag.llm --list-models          # which Gemini models your key can use
python -m taxrag.answer "Quais são as alíquotas do IBS e da CBS em 2026?"
python -m taxrag.eval_answers --sleep 6     # full evaluation; results saved in eval/results/
```

The judge in `eval_answers` is an LLM (same provider unless `--judge-provider` is set). It is a fast proxy
with a known self-preference bias, so its verdicts are saved next to each answer for manual review.

## MCP server

| Tool | What it returns | Calls an LLM |
|---|---|---|
| `search_provisions` | ranked provisions with text, citation and source URL | no* |
| `get_provision` | full text of a named provision ("art. 31 da LC 214") | no |
| `ask_tax_reform` | written answer with status and validated citations | yes (`LLM_PROVIDER`) |
| `search_official_base` | technical notes, acts, SAP Notes and agenda items on a topic | no |
| `get_official_item` | current version, dates and link of a named document | no |
| `list_deadlines` | agenda between two dates | no |
| `get_note_item` | validation rule, layout field or rejection number of a technical note, with page | no |
| `search_note` | rules, fields and text of a technical note on a topic | no |

The next three read the **official base**: JSON files with public data, kept by a separate
monitoring agent in a synced folder. Set `OFFICIAL_BASE_DIR` in `.env` to use them. The files are not
part of this repository. They are reloaded when they change, and every answer carries the date of the data.

The last two read the **technical notes** from a folder of official PDFs (`TECH_NOTES_DIR`). Only NT 2025.002
is supported so far, because each layout is checked before it is trusted. Two details matter:

- Deleted rules stay in the PDF, struck through. The strike is a line drawn over the letters, not a text
  attribute, so a plain extraction would present them as valid. They are detected by position and kept apart.
- The newest version in the folder is used. It is indexed once, in the background, and cached.

\* With a hosted `EMBEDDINGS` backend, the query is sent to that provider to be embedded.

```bash
pip install -e ".[mcp]"
# optional: build the embeddings once; until then the server uses lexical search and says so
python -m taxrag.eval_retrieval --dense gemini:gemini-embedding-001

# register in Claude Code (use the venv's Python, with its full path)
claude mcp add tax-reform-rag --scope user -- /path/to/.venv/bin/python -m taxrag.mcp_server
# Windows: C:\path\to\.venv\Scripts\python.exe -m taxrag.mcp_server
```

Do not send client data in the questions.

## Project layout

```
src/taxrag/legal_parser.py   # legislation → citable chunks (articles, amendments, annexes)
src/taxrag/ingest.py         # builds data/processed/chunks.jsonl
src/taxrag/retrieval/        # text normalization, BM25, references, dense, hybrid (RRF)
src/taxrag/eval_retrieval.py # hit@k / MRR against eval/questions.jsonl
src/taxrag/llm.py            # Gemini (REST, stdlib) / OpenAI / Anthropic behind one interface
src/taxrag/answer.py         # grounded answers with validated citations
src/taxrag/mcp_server.py     # MCP server (stdio), read-only tools
src/taxrag/technical_note.py # NT parser: rules, fields and struck-through text
src/taxrag/note_library.py   # newest version of each note, background indexing, cache
src/taxrag/official_base.py  # reader for the daily-updated public data
src/taxrag/eval_answers.py   # end-to-end answer evaluation with an LLM judge
data/raw/                    # official texts (public domain), versioned
notes/                       # original domain notes on SAP procurement impact
eval/                        # expert-written question set
tests/                       # pytest, runs in CI
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env   # (cp on Linux/macOS) then add your API key
pytest -q
python -m taxrag.ingest                 # rebuild the corpus from data/raw/
python -m taxrag.eval_retrieval         # lexical retrieval metrics

# dense retrieval (pick one)
python -m taxrag.eval_retrieval --dense gemini:gemini-embedding-001     # free tier, needs GEMINI_API_KEY
pip install -e ".[local]"  && python -m taxrag.eval_retrieval --dense local:BAAI/bge-m3
pip install -e ".[openai]" && OPENAI_API_KEY=... python -m taxrag.eval_retrieval --dense openai:text-embedding-3-small
```

## Author

**Samuel Konig**: SAP S/4HANA MM consultant moving into AI engineering · [LinkedIn](https://www.linkedin.com/in/samuelkonig/)
