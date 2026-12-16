# HDFC Credit Card RAG System

## Run with Docker

```bash
docker compose up --build
```

After Qdrant and Ollama have started, pull the required models and index the
card data:

```bash
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.1:8b
docker compose exec app python -m src.ingestion.vector_store
```

Open `http://localhost:8000`.

## Run with a local virtual environment

Start Qdrant and Ollama first, make sure the required models are available, and
ensure their URLs match `QDRANT_URL` and `OLLAMA_BASE_URL` (defaults:
`localhost:6333` and `localhost:11434`). Then index the card data and start
Chainlit:

```bash
./venv/bin/python -m src.ingestion.vector_store
./venv/bin/chainlit run src/app.py --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

## Project structure

```text
.
├── data/
│   ├── evaluation/test_cases.json
│   └── hdfc_credit_cards.xlsx
├── docker/
│   └── Dockerfile
├── reports/
│   └── rag_evaluation_results.json
├── src/
│   ├── app.py
│   ├── config/settings.py
│   ├── evaluation/evaluate.py
│   ├── ingestion/
│   │   ├── excel_loader.py
│   │   └── vector_store.py
│   └── rag/chain.py
├── tests/
│   ├── test_app.py
│   ├── test_evaluation.py
│   ├── test_ingestion.py
│   └── test_retrieval.py
├── .env.example
├── Deliverables.docx
├── HDFC_Credit_Card_RAG_Presentation.pptx
├── chainlit.md
├── docker-compose.yml
├── requirements.txt
└── README.md
```

`data/evaluation/test_cases.json` is kept separate from the Excel knowledge
source; the evaluator uses it for reference questions and expected source IDs.
The tree omits local configuration, virtual environments, caches, and runtime
database/model files.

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