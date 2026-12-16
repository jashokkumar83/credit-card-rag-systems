
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.ingestion.excel_loader import load_excel
from src.config.settings import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EXCEL_DATA_PATH,
    OLLAMA_BASE_URL,
    QDRANT_URL,
)


def create_vector_store():
    documents = load_excel(EXCEL_DATA_PATH)
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    client = QdrantClient(url=QDRANT_URL)

    # Rebuild collection during initial development.
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        force_recreate=True
    )

    print("Documents successfully indexed!")

    return vector_store


if __name__ == "__main__":
    create_vector_store()
