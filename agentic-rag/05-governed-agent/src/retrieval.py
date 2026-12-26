"""Retrieval primitives used by the agent tools.

Three retrieval shapes the agent can reach for:

    - search: semantic top-k with optional metadata filters.
    - list_artifacts: enumerate artifacts by filter (no query).
    - get_artifact: fetch a single artifact's full text by ID.

Each returns plain dicts so they serialize cleanly into the agent's
tool-result messages.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection
from .corpus import CORPUS


def ingest_corpus(collection: Optional[Collection] = None) -> int:
    coll = collection if collection is not None else get_collection()
    coll.upsert(
        ids=[a.artifact_id for a in CORPUS],
        documents=[a.text for a in CORPUS],
        metadatas=[a.as_metadata() for a in CORPUS],
    )
    return coll.count()


def _where_from(filters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert a filter dict into ChromaDB's `where` syntax."""
    clauses = {k: v for k, v in filters.items() if v is not None}
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses
    return {"$and": [{k: v} for k, v in clauses.items()]}


def _hit(chunk_id: str, text: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    meta = meta or {}
    return {
        "artifact_id": meta.get("artifact_id", chunk_id),
        "artifact_type": meta.get("artifact_type", "unknown"),
        "source": meta.get("source", "unknown"),
        "project": meta.get("project", "unknown"),
        "asil": meta.get("asil"),
        "text": text,
    }


def search(
    query: str,
    top_k: int = 3,
    artifact_type: Optional[str] = None,
    project: Optional[str] = None,
    collection: Optional[Collection] = None,
) -> List[Dict[str, Any]]:
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    coll = collection if collection is not None else get_collection()
    total = coll.count()
    if total == 0:
        return []
    kwargs: Dict[str, Any] = {
        "query_texts": [query],
        "n_results": min(top_k, total),
        "include": ["documents", "metadatas", "distances"],
    }
    where = _where_from({"artifact_type": artifact_type, "project": project})
    if where:
        kwargs["where"] = where
    result = coll.query(**kwargs)
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    hits: List[Dict[str, Any]] = []
    for cid, text, meta, dist in zip(ids, docs, metas, dists):
        hit = _hit(cid, text, meta)
        hit["distance"] = float(dist)
        hits.append(hit)
    return hits


def list_artifacts(
    artifact_type: Optional[str] = None,
    project: Optional[str] = None,
    collection: Optional[Collection] = None,
) -> List[Dict[str, Any]]:
    """Enumerate matching artifacts without semantic ranking."""
    coll = collection if collection is not None else get_collection()
    kwargs: Dict[str, Any] = {"include": ["documents", "metadatas"]}
    where = _where_from({"artifact_type": artifact_type, "project": project})
    if where:
        kwargs["where"] = where
    result = coll.get(**kwargs)
    hits: List[Dict[str, Any]] = []
    for cid, text, meta in zip(
        result["ids"], result["documents"], result["metadatas"]
    ):
        hits.append(_hit(cid, text, meta))
    return hits


def get_artifact(
    artifact_id: str,
    collection: Optional[Collection] = None,
) -> Optional[Dict[str, Any]]:
    """Return a single artifact by ID or None if not found."""
    coll = collection if collection is not None else get_collection()
    result = coll.get(ids=[artifact_id], include=["documents", "metadatas"])
    if not result["ids"]:
        return None
    return _hit(result["ids"][0], result["documents"][0], result["metadatas"][0])
