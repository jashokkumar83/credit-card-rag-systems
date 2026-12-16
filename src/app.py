
import chainlit as cl

from src.rag.chain import ask_question


@cl.on_chat_start
async def start():

    await cl.Message(
        content="""
        # HDFC Credit Card Assistant

        Welcome!

        You can ask me about:

        - Credit card features
        - Cashback benefits
        - Rewards
        - Entertainment benefits
        - Credit card comparisons
        """
    ).send()


@cl.on_message
async def main(message: cl.Message):

    answer, sources = ask_question(message.content)

    source_text = "\n\n### Sources\n"

    for source in sources:
        source_text += (
            f"- {source['credit_card_name']} "
            f"({source['document_id']})\n"
        )

    await cl.Message(
        content=answer + source_text
    ).send()
