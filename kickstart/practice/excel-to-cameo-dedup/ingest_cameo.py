"""Ingest the existing Cameo requirements CSV into ChromaDB.

Reads data/cameo_requirements.csv, embeds each requirement with the
local Ollama model, and upserts into a persistent collection. Rerunning
is safe: documents are upserted by `req_id`, so duplicates cannot stack.

References
----------
nomic-embed-text (the embedding model):
    Nussbaum et al., "Nomic Embed: Training a Reproducible Long Context
    Text Embedder" (2024). https://arxiv.org/abs/2402.01613
    Ollama library page: https://ollama.com/library/nomic-embed-text
LangChain Chroma integration:
    https://python.langchain.com/docs/integrations/vectorstores/chroma/
    https://github.com/langchain-ai/langchain-chroma
ChromaDB:
    https://docs.trychroma.com/   https://github.com/chroma-core/chroma
Ollama (local model serving):
    https://ollama.com/            https://github.com/ollama/ollama
Books:
    "Hands-On Large Language Models" - Alammar & Grootendorst
    (O'Reilly, 2024). Chapters on embeddings and vector stores.
    https://github.com/HandsOnLLM/Hands-On-Large-Language-Models
    "Natural Language Processing with Transformers" - Tunstall,
    von Werra, Wolf (O'Reilly, 2022). Transformer + embedding
    fundamentals.
    https://github.com/nlp-with-transformers/notebooks
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

# ---- paths & config -----------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "cameo_requirements.csv"
DB_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "cameo_requirements"
EMBEDDING_MODEL = "nomic-embed-text"

REQUIRED_COLUMNS = {"req_id", "project", "asil", "text"}


def load_documents(csv_path: Path) -> Tuple[List[Document], List[str]]:
    """Read the Cameo requirements CSV into LangChain Documents.

    Metadata keeps project + ASIL alongside the text so downstream
    filtering (by project, by ASIL) is a one-liner later.
    """
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV {csv_path.name} is missing required columns: {sorted(missing)}"
        )
    df = df.fillna({"asil": "", "project": ""})

    documents: List[Document] = []
    ids: List[str] = []
    for row in df.itertuples(index=False):
        documents.append(
            Document(
                page_content=str(row.text),
                metadata={
                    "req_id": str(row.req_id),
                    "project": str(row.project),
                    "asil": str(row.asil),
                },
            )
        )
        ids.append(str(row.req_id))
    return documents, ids


def ingest(csv_path: Path = CSV_PATH, db_dir: str = DB_DIR) -> int:
    """Run the full ingest. Returns the document count after upsert."""
    documents, ids = load_documents(csv_path)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=db_dir,
    )
    vector_store.add_documents(documents=documents, ids=ids)
    stored = vector_store.get()
    return len(stored["ids"])


def main() -> int:
    if not CSV_PATH.exists():
        print(f"Error: requirements CSV not found at {CSV_PATH}", file=sys.stderr)
        return 1
    print(f"Loading requirements from {CSV_PATH} ...")
    try:
        total = ingest()
    except Exception as exc:  # production-grade: fail loudly, not silently
        print(f"Error during ingest: {exc}", file=sys.stderr)
        return 2
    print(
        f"Done. Collection {COLLECTION_NAME!r} at {DB_DIR} now holds "
        f"{total} requirements."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
