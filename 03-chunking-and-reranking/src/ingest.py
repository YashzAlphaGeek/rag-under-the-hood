"""Ingestion pipeline: file -> chunker -> embeddings -> ChromaDB.

Picks the chunker by file extension. `.reqif` -> ReqIFChunker,
anything else -> TextChunker. This is the whole orchestration layer.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection
from .chunkers import Chunk, ReqIFChunker, TextChunker
from .chunkers.base import Chunker


def chunker_for(path: Path) -> Chunker:
    """Return the chunker that matches the file's extension."""
    suffix = path.suffix.lower()
    if suffix == ".reqif":
        return ReqIFChunker()
    # Fallback for .txt, .md, and anything else resembling prose.
    return TextChunker(source_label=path.name, id_prefix=path.stem)


def ingest_file(
    file_path: Path,
    collection: Optional[Collection] = None,
) -> List[Chunk]:
    """Read, chunk, and upsert a single source file. Returns the chunks."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    chunks = chunker_for(path).chunk(source)
    if not chunks:
        return []
    coll = collection if collection is not None else get_collection()
    coll.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    return chunks


def list_chunks(collection: Optional[Collection] = None) -> dict:
    coll = collection if collection is not None else get_collection()
    return coll.get(include=["documents", "metadatas"])


def collection_stats(collection: Optional[Collection] = None) -> dict:
    coll = collection if collection is not None else get_collection()
    return {"name": coll.name, "count": coll.count()}
