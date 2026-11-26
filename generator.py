import os
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


def generate_answer(question, context):

    prompt = f"""
You are a helpful document-based assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context,
say:

"I could not find this information in the provided documents."

Do not make up information.

Context:
{context}

Question:
{question}
"""

    response = client.responses.create(
        model="gpt-5-mini",
        input=prompt
    )

    return response.output_text

