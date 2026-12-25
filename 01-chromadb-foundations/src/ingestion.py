"""Document ingestion.

Stable IDs + upsert means re-running this is safe and idempotent — no
duplicates, no silent appends.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection


@dataclass(frozen=True)
class SampleDoc:
    doc_id: str
    text: str
    category: str


SAMPLE_DOCUMENTS: List[SampleDoc] = [
    SampleDoc(
        doc_id="doc_java",
        text=(
            "Java is a high-level, class-based, object-oriented programming language "
            "designed to have as few implementation dependencies as possible. It "
            "runs on the Java Virtual Machine (JVM) and powers enterprise backends, "
            "Android apps, and large-scale distributed systems."
        ),
        category="programming-language",
    ),
    SampleDoc(
        doc_id="doc_python_ml",
        text=(
            "Python is widely used for machine learning because of its rich "
            "ecosystem of libraries like NumPy, pandas, PyTorch, and scikit-learn. "
            "Its clean syntax lets data scientists prototype models quickly and "
            "move from experimentation to production without switching languages."
        ),
        category="programming-language",
    ),
    SampleDoc(
        doc_id="doc_chromadb",
        text=(
            "ChromaDB is an open-source vector database built for AI applications. "
            "It stores embeddings alongside the original documents and supports "
            "fast nearest-neighbor search, making it a popular choice for "
            "retrieval-augmented generation (RAG) prototypes."
        ),
        category="vector-database",
    ),
    SampleDoc(
        doc_id="doc_embeddings",
        text=(
            "A text embedding is a fixed-length numerical vector that captures the "
            "meaning of a piece of text. Similar sentences are mapped to nearby "
            "points in the embedding space, which is what makes semantic search "
            "possible — the database compares vectors, not keywords."
        ),
        category="concept",
    ),
    SampleDoc(
        doc_id="doc_spring_boot",
        text=(
            "Spring Boot is a Java framework for building production-ready "
            "microservices with minimal configuration. It bundles an embedded "
            "server, auto-configuration, and a large ecosystem of starters so "
            "developers can go from zero to a running REST API in minutes."
        ),
        category="framework",
    ),
]


def ingest_sample_documents(collection: Optional[Collection] = None) -> int:
    """Upsert the built-in sample documents into the collection.

    Returns the total document count in the collection after the upsert.
    Upsert is idempotent: re-running does not create duplicates.
    """
    coll = collection if collection is not None else get_collection()
    coll.upsert(
        ids=[d.doc_id for d in SAMPLE_DOCUMENTS],
        documents=[d.text for d in SAMPLE_DOCUMENTS],
        metadatas=[{"category": d.category} for d in SAMPLE_DOCUMENTS],
    )
    return coll.count()


def list_documents(collection: Optional[Collection] = None) -> dict:
    """Return all stored documents (ids, text, metadata) without embeddings."""
    coll = collection if collection is not None else get_collection()
    return coll.get(include=["documents", "metadatas"])


def collection_stats(collection: Optional[Collection] = None) -> dict:
    """Return a tiny stats dict for the CLI summary screen."""
    coll = collection if collection is not None else get_collection()
    return {
        "name": coll.name,
        "count": coll.count(),
    }
