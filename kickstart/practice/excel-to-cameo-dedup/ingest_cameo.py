"""Ingest the existing Cameo requirements into ChromaDB.

Reads data/cameo_requirements.csv, embeds each requirement's text with
the local embedding model, and upserts into a persistent collection so
subsequent runs do not create duplicates.

NOTE: skeleton only. Fill in during the practice session.
"""
from __future__ import annotations

from pathlib import Path

# ---- paths --------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "cameo_requirements.csv"
DB_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "cameo_requirements"


def main() -> None:
    # TODO (practice session):
    # 1. Read CSV with pandas:
    #        df = pd.read_csv(CSV_PATH)
    # 2. Build Document objects, carrying req_id/project/asil as metadata:
    #        documents = [Document(page_content=row.text,
    #                              metadata={"req_id": row.req_id,
    #                                        "project": row.project,
    #                                        "asil": row.asil})
    #                     for row in df.itertuples()]
    # 3. Initialize the embedding model (same one check_candidates.py uses):
    #        embeddings = OllamaEmbeddings(model="nomic-embed-text")
    # 4. Open the persistent ChromaDB collection:
    #        vector_store = Chroma(collection_name=COLLECTION_NAME,
    #                              embedding_function=embeddings,
    #                              persist_directory=DB_DIR)
    # 5. Upsert by req_id so reruns stay idempotent:
    #        vector_store.add_documents(documents, ids=df["req_id"].tolist())
    raise NotImplementedError("Fill in during the practice session.")


if __name__ == "__main__":
    main()
