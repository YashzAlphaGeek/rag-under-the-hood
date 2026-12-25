"""Ingest the MBSE sample corpus into ChromaDB.

Uses `upsert` with the artifact_id as the stable primary key so rerunning
ingestion is idempotent - no duplicates, no drift.
"""
from __future__ import annotations

from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .artifacts import MBSE_CORPUS, Artifact
from .chroma_client import get_collection


def ingest_corpus(
    artifacts: Optional[List[Artifact]] = None,
    collection: Optional[Collection] = None,
) -> int:
    """Upsert the artifacts into the collection.

    Returns the collection's total artifact count after upsert.
    """
    coll = collection if collection is not None else get_collection()
    docs = artifacts if artifacts is not None else MBSE_CORPUS
    coll.upsert(
        ids=[a.artifact_id for a in docs],
        documents=[a.text for a in docs],
        metadatas=[a.as_metadata() for a in docs],
    )
    return coll.count()


def list_artifacts(collection: Optional[Collection] = None) -> dict:
    """Fetch every stored artifact (ids, documents, metadata) with no embeddings."""
    coll = collection if collection is not None else get_collection()
    return coll.get(include=["documents", "metadatas"])


def collection_stats(collection: Optional[Collection] = None) -> dict:
    coll = collection if collection is not None else get_collection()
    return {"name": coll.name, "count": coll.count()}
