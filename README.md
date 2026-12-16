# HDFC Credit Card RAG System

Run the full stack:

```bash
docker compose up --build
```

Open `http://localhost:8000`.

Before asking questions, index the card data:

```bash
docker compose exec app python -m src.ingestion.vector_store
```

## Evaluate RAG quality

The evaluation questions and reference answers are kept separately from the
credit-card source data in `data/evaluation/test_cases.json`; they are not
indexed into Qdrant. After indexing the card data and starting Qdrant and Ollama,
run the evaluator from the repository root:

```bash
./venv/bin/python -m src.evaluation.evaluate
```

The detailed per-question report is written to
`reports/rag_evaluation_results.json`. Scores are macro-averaged across the
evaluation set. Cosine similarities range from -1 to 1; the other metrics range
from 0 to 1:

- **Semantic similarity**: cosine similarity between answer and reference-answer
  embeddings.
- **Context similarity**: cosine similarity between retrieved context and the
  reference card text identified by each test case.
- **Faithfulness**: proportion of factual answer claims judged supported by the
  retrieved context using the configured local Ollama chat model; clear
  abstentions are excluded from claim counts.
- **Hallucination rate**: proportion of factual answer claims judged unsupported
  by that same judge; this is `1 - faithfulness`.
- **ROUGE-1**, **ROUGE-2**, and **ROUGE-L**: token-overlap F1 scores.
- **BLEU**: epsilon-smoothed sentence BLEU-4 (zero-match n-gram precision uses
  0.1/count; orders with no candidate n-grams are excluded).

The lexical metrics compare wording with the reference answers, while the
faithfulness and hallucination metrics use an LLM judge; review per-question
results as well as the aggregate scores.

### Baseline results

Measured on 5 evaluation cases using `llama3.1:8b` and `nomic-embed-text`.
These are macro-averaged baseline scores; the small evaluation set is indicative
rather than conclusive.

| Metric | Score |
| --- | ---: |
| Semantic Similarity | 0.9554 |
| Context Similarity | 0.9692 |
| Faithfulness | 1.0000 |
| Hallucination Rate | 0.0000 |
| ROUGE-1 | 0.7676 |
| ROUGE-2 | 0.5587 |
| ROUGE-L | 0.7336 |
| BLEU | 0.4517 |

### Test results

Command: `./venv/bin/python -m pytest -q`

**13 passed, 0 failed.** Coverage includes ingestion, retrieval, Chainlit
message handling, evaluation metrics, and abstention handling.