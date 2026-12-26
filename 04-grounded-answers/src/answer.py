"""End-to-end orchestration: retrieve -> prompt -> LLM -> validate citations.

This is the whole RAG loop in ~10 lines of orchestration. The
interesting work happens in the four building blocks it calls.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .citations import CitationReport, validate_citations
from .ollama_client import DEFAULT_MODEL, OllamaOptions, generate
from .prompt import build_prompt
from .retrieval import DEFAULT_TOP_K, RetrievedChunk, retrieve


@dataclass(frozen=True)
class GroundedAnswer:
    question: str
    retrieved: List[RetrievedChunk]
    prompt: str
    answer_text: str
    citations: CitationReport


def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    model: str = DEFAULT_MODEL,
    options: Optional[OllamaOptions] = None,
    collection: Optional[Collection] = None,
) -> GroundedAnswer:
    """Run the full retrieve -> generate -> validate loop for one question."""
    retrieved = retrieve(question, top_k=top_k, collection=collection)
    prompt = build_prompt(question, retrieved)
    answer_text = generate(
        prompt=prompt,
        model=model,
        options=options or OllamaOptions(),
    )
    report = validate_citations(answer_text, retrieved)
    return GroundedAnswer(
        question=question,
        retrieved=retrieved,
        prompt=prompt,
        answer_text=answer_text,
        citations=report,
    )
