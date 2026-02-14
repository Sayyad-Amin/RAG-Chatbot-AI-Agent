import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

GENERATION_MODEL = "gpt-4o"
MAX_CONTEXT_LENGTH = 12000

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided document context. "
    "If the context doesn't contain enough information to answer the question, say so clearly. "
    "Do not make up information. Cite which document(s) you're drawing from when relevant."
)

NO_DOCS_PROMPT = (
    "You are a helpful assistant. No documents have been uploaded yet. "
    "Let the user know they need to upload a PDF document first before you can answer questions about it."
)


def build_prompt(question: str, context_chunks: list[dict]) -> list[dict]:
    """Construct the messages array for the OpenAI chat API."""
    if not context_chunks:
        return [
            {"role": "system", "content": NO_DOCS_PROMPT},
            {"role": "user", "content": question},
        ]

    context_parts = []
    total_length = 0
    for i, chunk in enumerate(context_chunks, 1):
        entry = f"[{i}] (Source: {chunk.get('source', 'unknown')})\n{chunk['text']}"
        if total_length + len(entry) > MAX_CONTEXT_LENGTH:
            break
        context_parts.append(entry)
        total_length += len(entry)

    context_text = "\n\n".join(context_parts)
    user_message = f"Context from documents:\n\n{context_text}\n\nQuestion: {question}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """Generate an answer using GPT-4o given context and question."""
    client = OpenAI()
    messages = build_prompt(question, context_chunks)

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=messages,
        temperature=0.3,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python generate_response.py <question> [context_json_file]")
        sys.exit(1)

    question = sys.argv[1]
    context = []
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as f:
            context = json.load(f)

    answer = generate_answer(question, context)
    print(answer)
