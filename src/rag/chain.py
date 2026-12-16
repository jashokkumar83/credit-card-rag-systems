
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from qdrant_client import QdrantClient

COLLECTION_NAME = "hdfc_credit_cards"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

client = QdrantClient(
    url="http://localhost:6333"
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0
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

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    sources = [
        doc.metadata for doc in docs
    ]

    return response.content, sources
