"""Top-K semantic retrieval used by the answer orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection
from .corpus import CORPUS

DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class RetrievedChunk:
    artifact_id: str
    artifact_type: str
    source: str
    text: str
    distance: float

    def citation_label(self) -> str:
        """Render a one-line label for the prompt context block."""
        return f"[{self.artifact_id}] ({self.artifact_type} - {self.source})"


def ingest_corpus(collection: Optional[Collection] = None) -> int:
    coll = collection if collection is not None else get_collection()
    coll.upsert(
        ids=[a.artifact_id for a in CORPUS],
        documents=[a.text for a in CORPUS],
        metadatas=[a.as_metadata() for a in CORPUS],
    )
    return coll.count()


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    collection: Optional[Collection] = None,
) -> List[RetrievedChunk]:
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    coll = collection if collection is not None else get_collection()
    total = coll.count()
    if total == 0:
        return []
    result = coll.query(
        query_texts=[query],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    out: List[RetrievedChunk] = []
    for cid, text, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        out.append(
            RetrievedChunk(
                artifact_id=meta.get("artifact_id", cid),
                artifact_type=meta.get("artifact_type", "unknown"),
                source=meta.get("source", "unknown"),
                text=text,
                distance=float(dist),
            )
        )
    return out
