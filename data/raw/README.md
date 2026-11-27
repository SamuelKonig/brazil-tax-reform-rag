# Raw sources

Official texts are public (Brazilian Copyright Law, Lei 9.610/1998, art. 8, IV), but they are
downloaded locally instead of committed so the corpus always reflects the latest consolidated version.

| File | Source |
|---|---|
| `lcp214.htm` | [LC 214/2025](https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm) |
| `emc132.htm` | [EC 132/2023](https://www.planalto.gov.br/ccivil_03/constituicao/emendas/emc/emc132.htm) |

Open each link in a browser, save the page as **HTML only** with the file name above,
set the download date as `version` in `src/taxrag/ingest.py`, then run:

```bash
python -m taxrag.ingest
```
