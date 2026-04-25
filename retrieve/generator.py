"""Build a citation-aware prompt and call Groq for the final answer."""
from typing import Iterator
from groq import Groq

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import GROQ_API_KEY, GROQ_MODEL
from retrieve.retriever import RetrievedChunk


SYSTEM_PROMPT = """You answer questions about scientific papers using ONLY the \
context provided below. Each context block is labeled [Source N]. When you make \
a claim, cite the source inline like [Source 1] or [Source 2, 3].

Rules:
- If the context does not contain the answer, say so plainly. Do not invent.
- Prefer specific, technical answers over vague summaries.
- When comparing things, structure the comparison clearly.
- Do not cite sources you did not actually use."""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[Source {i}] {c.citation}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def build_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict]:
    if not chunks:
        user_content = (
            f"Question: {query}\n\n"
            "(No context was retrieved — the index appears to be empty. "
            "Tell the user to add PDFs and run the indexer.)"
        )
    else:
        context = _format_context(chunks)
        user_content = f"Context:\n\n{context}\n\nQuestion: {query}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def answer_stream(
    query: str, chunks: list[RetrievedChunk]
) -> Iterator[str]:
    """Stream the answer token-by-token for a snappy UI."""
    if not GROQ_API_KEY:
        yield "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        return

    client = Groq(api_key=GROQ_API_KEY)
    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=build_messages(query, chunks),
        temperature=0.2,
        max_tokens=1024,
        stream=True,
    )
    for event in stream:
        delta = event.choices[0].delta.content
        if delta:
            yield delta
