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