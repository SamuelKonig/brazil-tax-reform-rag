# Evaluation set

`questions.jsonl` has one question per line:

```json
{"id": "q002", "topic": "transition", "question": "...", "answer": "...",
 "sources": ["LC 214/2025, art. 343", "..."], "expected_behavior": "answer",
 "faq_origin": ["..."], "status": "draft - pending expert review"}
```

- **Questions** were selected from the most recurring topics in public FAQs (Ministério da Fazenda,
  Receita Federal, Sebrae) and business press, so the set reflects what people actually ask.
- **Answers and sources** are written from the legal text in this repository. `sources` lists every
  provision that supports the answer; retrieval counts as a hit if any of them is retrieved.
- `expected_behavior: partial_or_refuse` marks questions the law does not answer directly (e.g. a
  single "standard rate"). The assistant must not invent a number there.
- `tests/test_eval_set.py` fails if a cited provision does not exist in the corpus.
- Every item stays `draft` until reviewed by a domain expert.

Planned metrics: retrieval recall@k on `sources`, answer faithfulness, citation accuracy and
correct refusal on `partial_or_refuse` items.

## Changelog

- 2026-11-30: q004 sources completed with LC 214/2025, art. 344 (2027–2028 IBS rates), found while reviewing
  retrieval misses and verified against the legal text.
- 2026-12-16: q004 sources completed with LC 214/2025 arts. 342, 501 (amending LC 87/1996, the ICMS law) and
  508 (amending LC 116/2003, the ISS law), which implement the 2029–2032 ICMS/ISS reduction. Found while
  analysing a retrieval miss; verified against the legal text.
