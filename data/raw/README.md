# Raw sources

Official legal texts are not protected by copyright in Brazil (Lei 9.610/1998, art. 8º, IV),
so the compiled versions used to build the index are committed here for reproducibility.

| File | Source | Retrieved |
|---|---|---|
| `lcp214.txt` | [LC 214/2025](https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm) (compiled, incl. LC 227/2026 and LC 235/2026) | 2026-11-27 |
| `emc132.txt` | [EC 132/2023](https://www.planalto.gov.br/ccivil_03/constituicao/emendas/emc/emc132.htm) | 2026-11-27 |

To refresh: open the page, select all, copy, and save as UTF-8 text with the same file name
(saving the page as HTML also works). Update `version` in `src/taxrag/ingest.py`, then run
`python -m taxrag.ingest`.

Plain-text copies lose the strike-through that marks superseded wording. The parser resolves it
using the "(Redação dada ...)" notes; see `src/taxrag/legal_parser.py`.
