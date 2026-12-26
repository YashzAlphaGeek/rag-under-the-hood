"""Chunker contract.

A `Chunk` is the atomic unit we embed and store. It carries:
    - a stable `chunk_id` (used as ChromaDB primary key and citation)
    - the `text` to embed
    - `metadata` for filtering and for the citation line

A `Chunker` is anything that turns a raw source document into a list of
Chunks. Every domain-specific chunker in this module must follow this
protocol so the ingestion pipeline stays uniform.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Protocol


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)

    def citation(self) -> str:
        """Render a one-line citation for the CLI output."""
        parts = [self.chunk_id]
        if (artifact_type := self.metadata.get("artifact_type")):
            parts.append(artifact_type)
        if (source := self.metadata.get("source")):
            parts.append(source)
        if (asil := self.metadata.get("asil")):
            parts.append(f"ASIL {asil}")
        return " - ".join(parts)


class Chunker(Protocol):
    """Contract every chunker in this package implements."""

    def chunk(self, source: str) -> List[Chunk]:
        """Turn a source string (file contents) into a list of Chunks."""
        ...
