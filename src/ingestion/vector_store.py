
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.ingestion.excel_loader import load_excel


COLLECTION_NAME = "hdfc_credit_cards"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)


def create_vector_store():

    documents = load_excel(
        "data/hdfc_credit_cards.xlsx"
    )

    client = QdrantClient(
        url="http://localhost:6333"
    )

    # Rebuild collection during initial development.
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url="http://localhost:6333",
        collection_name=COLLECTION_NAME,
        force_recreate=True
    )

    print("Documents successfully indexed!")

    return vector_store


if __name__ == "__main__":
    create_vector_store()
