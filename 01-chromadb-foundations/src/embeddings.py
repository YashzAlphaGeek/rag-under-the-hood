"""Embedding generation and inspection helpers.

We go through the *same* embedding function the collection uses so that
indexing and inspection cannot drift apart. That's a load-bearing invariant
for semantic search to work.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection, get_embedding_function


@dataclass(frozen=True)
class EmbeddingPreview:
    text: str
    dimensions: int
    first_values: List[float]
    full_vector: List[float]


def generate_embedding(text: str) -> EmbeddingPreview:
    """Embed arbitrary text using the same model the DB uses for ingestion."""
    if not text or not text.strip():
        raise ValueError("Cannot embed empty text.")

    embed_fn = get_embedding_function()
    # ChromaDB's embedding functions are batch-oriented; wrap/unwrap the list.
    vectors: Sequence[Sequence[float]] = embed_fn([text])
    # ONNX backend returns numpy arrays — cast to plain Python floats so the
    # CLI preview isn't noisy with `np.float32(...)` wrappers.
    vector = [float(v) for v in vectors[0]]
    return EmbeddingPreview(
        text=text,
        dimensions=len(vector),
        first_values=vector[:10],
        full_vector=vector,
    )


def inspect_stored_embedding(
    doc_id: str, collection: Optional[Collection] = None
) -> EmbeddingPreview:
    """Fetch a stored embedding by document ID.

    Raises KeyError if the ID is not present in the collection.
    """
    coll = collection if collection is not None else get_collection()
    result = coll.get(ids=[doc_id], include=["documents", "embeddings"])
    if not result["ids"]:
        raise KeyError(f"No document with id={doc_id!r} in collection {coll.name!r}.")

    vector = [float(v) for v in result["embeddings"][0]]
    return EmbeddingPreview(
        text=result["documents"][0],
        dimensions=len(vector),
        first_values=vector[:10],
        full_vector=vector,
    )


def list_stored_ids(collection: Optional[Collection] = None) -> List[str]:
    """List every stored document ID (handy for the CLI inspect flow)."""
    coll = collection if collection is not None else get_collection()
    return list(coll.get(include=[])["ids"])
