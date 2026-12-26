"""Augmented-prompt construction.

The prompt is the whole user-visible contract with the LLM:

    - System instructions pin down the behavior (cite every claim,
      refuse if the context does not cover the question, stay terse).
    - Context blocks give the model the retrieved chunks, each clearly
      delimited and prefixed with the artifact ID it must cite.
    - The user question is placed last, following the common best
      practice of ending the prompt with the thing the model should
      actually act on.

The output is a single string ready to send to Ollama. Keeping it
string-based (rather than framework-specific "message" lists) makes
the prompt easy to inspect, test, and share.
"""
from __future__ import annotations

from typing import Iterable, List

from .retrieval import RetrievedChunk

SYSTEM_INSTRUCTIONS = (
    "You are an engineering assistant answering questions about MBSE and "
    "requirements artifacts.\n"
    "\n"
    "Follow these rules strictly:\n"
    "1. Use ONLY the information in the Context block below. Do not use "
    "outside knowledge.\n"
    "2. Every factual statement you make MUST be followed by a citation in "
    "square brackets referencing the artifact_id, e.g. [REQ-SAF-0012].\n"
    "3. If a statement combines information from multiple artifacts, cite "
    "each one, e.g. [REQ-SAF-0012][SYSML-AIRBAG-ACU].\n"
    "4. If the Context does not cover the question, reply exactly: "
    "\"The retrieved context does not answer this question.\"\n"
    "5. Keep the answer concise. No preamble, no apologies, no headings."
)


def _format_context(chunks: Iterable[RetrievedChunk]) -> str:
    """Render the retrieved chunks as a labeled context block."""
    blocks: List[str] = []
    for chunk in chunks:
        blocks.append(
            f"--- {chunk.citation_label()} ---\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Assemble the final augmented prompt string."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    context = _format_context(chunks) if chunks else "(no context retrieved)"
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Answer:"
    )
