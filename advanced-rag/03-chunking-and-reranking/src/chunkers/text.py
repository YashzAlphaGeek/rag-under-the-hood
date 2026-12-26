"""Paragraph-based fallback chunker.

Not every artifact arrives in a structured format. A review-minutes
`.txt`, a design memo, or a wiki export is prose. For those we split by
blank-line-separated paragraphs with a hard character cap, so no single
chunk blows past the embedding model's useful context.
"""
from __future__ import annotations

import re
import uuid
from typing import List

from .base import Chunk

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n+")
DEFAULT_MAX_CHARS = 800


class TextChunker:
    """Split prose into paragraph chunks with a max-char cap."""

    def __init__(
        self,
        max_chars: int = DEFAULT_MAX_CHARS,
        source_label: str = "text",
        id_prefix: str = "txt",
    ):
        if max_chars <= 0:
            raise ValueError("max_chars must be positive.")
        self.max_chars = max_chars
        self.source_label = source_label
        self.id_prefix = id_prefix

    def chunk(self, source: str) -> List[Chunk]:
        paragraphs = [
            p.strip() for p in _PARAGRAPH_SPLIT.split(source) if p.strip()
        ]
        chunks: List[Chunk] = []
        counter = 0
        for para in paragraphs:
            for piece in self._split_paragraph(para):
                counter += 1
                chunk_id = f"{self.id_prefix}-{counter:04d}-{uuid.uuid4().hex[:6]}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=piece,
                        metadata={
                            "artifact_id": chunk_id,
                            "artifact_type": "prose",
                            "source": self.source_label,
                        },
                    )
                )
        return chunks

    def _split_paragraph(self, paragraph: str) -> List[str]:
        """Break a paragraph into pieces no longer than `max_chars`.

        We prefer to break on sentence boundaries; if none fit, we fall
        back to a hard character cut. Simple, deterministic, no deps.
        """
        if len(paragraph) <= self.max_chars:
            return [paragraph]

        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        pieces: List[str] = []
        current = ""
        for sentence in sentences:
            if not current:
                current = sentence
            elif len(current) + 1 + len(sentence) <= self.max_chars:
                current = f"{current} {sentence}"
            else:
                pieces.append(current)
                current = sentence
        if current:
            pieces.append(current)

        # Any single sentence longer than max_chars: hard cut.
        result: List[str] = []
        for piece in pieces:
            if len(piece) <= self.max_chars:
                result.append(piece)
            else:
                for start in range(0, len(piece), self.max_chars):
                    result.append(piece[start : start + self.max_chars])
        return result
