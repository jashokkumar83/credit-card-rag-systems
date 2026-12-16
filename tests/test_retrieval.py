from types import SimpleNamespace

import src.rag.chain as chain_module


def test_ask_question(monkeypatch):
    docs = [
        SimpleNamespace(
            page_content="Lounge access",
            metadata={
                "credit_card_name": "Card A",
                "document_id": "1",
            },
        )
    ]

    class Retriever:
        def invoke(self, question):
            assert question == "Does it include lounge access?"
            return docs

    class VectorStore:
        def as_retriever(self, search_kwargs):
            assert search_kwargs == {"k": 4}
            return Retriever()

    class LLM:
        def invoke(self, messages):
            content = messages[0].content
            assert "Does it include lounge access?" in content
            assert "Lounge access" in content
            return SimpleNamespace(content="Yes")

    monkeypatch.setattr(chain_module, "get_vector_store", lambda: VectorStore())
    monkeypatch.setattr(chain_module, "get_llm", lambda: LLM())

    answer, sources = chain_module.ask_question("Does it include lounge access?")

    assert answer == "Yes"
    assert sources == [docs[0].metadata]