
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config.settings import (
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    QDRANT_URL,
)

prompt = ChatPromptTemplate.from_template("""
You are an HDFC Bank credit card information assistant.

Answer the user's question using ONLY the provided context.

Instructions:
1. Do not invent credit card benefits.
2. Mention the credit card name.
3. Compare cards only when relevant information is available.
4. If the answer is unavailable, say that the information
   is not available in the knowledge base.
5. Provide source information when available.

Context:
{context}

Question:
{question}

Answer:
""")


def ask_question(question):
    answer, sources, _ = ask_question_with_context(question)
    return answer, sources


def ask_question_with_context(question):
    retriever = get_vector_store().as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    llm = get_llm()
    messages = prompt.format_messages(
        context=context,
        question=question,
    )
    response = llm.invoke(messages)

    sources = [
        doc.metadata for doc in docs
    ]

    return response.content, sources, context


def get_vector_store():
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    client = QdrantClient(url=QDRANT_URL)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def get_llm():
    return ChatOllama(
        model=CHAT_MODEL,
        temperature=0,
        base_url=OLLAMA_BASE_URL,
    )
