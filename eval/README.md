# Evaluation set

`questions.jsonl` will hold expert-written questions, one per line:

```json
{"id": "q001", "question": "...", "answer": "...", "sources": ["LC 214/2025, art. X"]}
```

Metrics planned: retrieval recall@k on `sources`, answer faithfulness, and citation accuracy.
