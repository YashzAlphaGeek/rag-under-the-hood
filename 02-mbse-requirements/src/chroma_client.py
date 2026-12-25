"""ChromaDB client for the MBSE corpus.

Mirrors the pattern from 01-chromadb-foundations but uses a separate
collection (`mbse_corpus`) and its own on-disk data dir so the two
modules never stomp on each other.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

COLLECTION_NAME = "mbse_corpus"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = MODULE_ROOT / "chroma_data"


def get_embedding_function() -> embedding_functions.DefaultEmbeddingFunction:
    """ChromaDB's default local embedder: ONNX export of all-MiniLM-L6-v2."""
    return embedding_functions.DefaultEmbeddingFunction()


def get_client(data_dir: Optional[Path] = None) -> ClientAPI:
    target = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target))


def get_collection(
    client: Optional[ClientAPI] = None,
    data_dir: Optional[Path] = None,
) -> Collection:
    active_client = client if client is not None else get_client(data_dir)
    return active_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
