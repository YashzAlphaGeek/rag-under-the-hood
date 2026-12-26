"""ChromaDB initialization and collection access.

Keeps database setup separate from ingestion and retrieval so the rest of the
app never has to care *where* or *how* the vector store is created.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

COLLECTION_NAME = "rag_learning"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Module-relative data directory keeps the DB local to this module, regardless
# of where the user runs python from.
MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = MODULE_ROOT / "chroma_data"


def get_embedding_function() -> embedding_functions.DefaultEmbeddingFunction:
    """Return ChromaDB's default local embedding function.

    This is an ONNX-exported `all-MiniLM-L6-v2`: same 384-dim model, no
    PyTorch dependency. ChromaDB downloads the ONNX weights (~80 MB) on
    first use and caches them under `~/.cache/chroma/onnx_models/`.
    """
    return embedding_functions.DefaultEmbeddingFunction()


def get_client(data_dir: Optional[Path] = None) -> ClientAPI:
    """Build a PersistentClient rooted at the given directory (defaults to ./chroma_data)."""
    target = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target))


def get_collection(
    client: Optional[ClientAPI] = None,
    data_dir: Optional[Path] = None,
) -> Collection:
    """Get-or-create the `rag_learning` collection using the default local embedder."""
    active_client = client if client is not None else get_client(data_dir)
    return active_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
