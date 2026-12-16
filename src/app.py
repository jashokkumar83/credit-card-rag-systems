import asyncio
import sys
from pathlib import Path
from textwrap import dedent

import chainlit as cl

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.chain import ask_question


@cl.on_chat_start
async def start():

    await cl.Message(
        content=dedent("""
        # HDFC Credit Card Assistant

        Welcome!

        You can ask me about:

        - Credit card features
        - Cashback benefits
        - Rewards
        - Entertainment benefits
        - Credit card comparisons
        """).strip()
    ).send()


@cl.on_message
async def main(message: cl.Message):
    try:
        answer, sources = await asyncio.to_thread(
            ask_question, message.content
        )

        source_text = "\n\n### Sources\n"
        for source in sources:
            card_name = source.get("credit_card_name", "Unknown card")
            document_id = source.get("document_id", "Unknown")
            source_text += f"- {card_name} ({document_id})\n"

        await cl.Message(content=answer + source_text).send()
    except Exception as exc:
        await cl.Message(
            content="I couldn't process that question right now. "
                    f"Please verify that Qdrant and Ollama are running. "
                    f"Error: {exc}"
        ).send()
