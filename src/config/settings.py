import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


QDRANT_URL = env("QDRANT_URL", "http://localhost:6333")
OLLAMA_BASE_URL = env("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = env("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = env("CHAT_MODEL", "llama3.1:8b")
COLLECTION_NAME = env("COLLECTION_NAME", "hdfc_credit_cards")
EXCEL_DATA_PATH = env(
    "EXCEL_DATA_PATH",
    str(PROJECT_ROOT / "data" / "hdfc_credit_cards.xlsx"),
)