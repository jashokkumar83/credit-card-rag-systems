import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


def test_main_offloads_question_and_startup_is_markdown(monkeypatch):
    fake_chainlit = SimpleNamespace(
        on_chat_start=lambda handler: handler,
        on_message=lambda handler: handler,
        Message=type("Message", (), {}),
    )
    monkeypatch.setitem(sys.modules, "chainlit", fake_chainlit)
    app_path = Path(__file__).parents[1] / "src" / "app.py"
    spec = importlib.util.spec_from_file_location("chainlit_app_test", app_path)
    assert spec is not None and spec.loader is not None
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    thread_call = {}
    sent_messages = []

    async def fake_to_thread(function, *args):
        thread_call["function"] = function
        thread_call["args"] = args
        return "Card answer", [
            {"credit_card_name": "Card A", "document_id": "ID-1"}
        ]

    class FakeMessage:
        def __init__(self, content):
            self.content = content

        async def send(self):
            sent_messages.append(self.content)

    monkeypatch.setattr(app.asyncio, "to_thread", fake_to_thread)
    monkeypatch.setattr(app.cl, "Message", FakeMessage)

    asyncio.run(app.start())
    welcome_message = sent_messages.pop()
    assert welcome_message.startswith("# HDFC Credit Card Assistant")
    assert "- Credit card features" in welcome_message

    asyncio.run(app.main(SimpleNamespace(content="Tell me about Card A")))

    assert thread_call == {
        "function": app.ask_question,
        "args": ("Tell me about Card A",),
    }
    assert sent_messages == [
        "Card answer\n\n### Sources\n- Card A (ID-1)\n"
    ]
