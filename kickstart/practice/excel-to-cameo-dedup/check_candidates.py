"""Check candidate requirements from Excel against the Cameo corpus
for semantic duplicates.

Reads data/new_candidates.xlsx, embeds each candidate with the SAME
embedding model used by ingest_cameo.py, runs a top-K similarity
search against ChromaDB, and labels each candidate with a verdict
driven by the distance threshold.

NOTE: skeleton only. Fill in during the practice session.
"""
from __future__ import annotations

from pathlib import Path

# ---- paths --------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CANDIDATES_PATH = BASE_DIR / "data" / "new_candidates.xlsx"
DB_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "cameo_requirements"

# ---- knobs --------------------------------------------------------------

TOP_K = 3
# Cosine distance thresholds, tuned per embedding model + corpus:
#     < DUPLICATE_THRESHOLD  -> LIKELY DUPLICATE
#     < UNCERTAIN_THRESHOLD  -> UNCERTAIN  (worth a human look)
#     otherwise              -> PROBABLY NEW
DUPLICATE_THRESHOLD = 0.25
UNCERTAIN_THRESHOLD = 0.45


def main() -> None:
    # TODO (practice session): HYBRID SEARCH via LangChain EnsembleRetriever
    # 1. Read Excel with pandas (needs openpyxl under the hood):
    #        df = pd.read_excel(CANDIDATES_PATH, engine="openpyxl")
    # 2. Open the SAME Chroma collection the ingest wrote to:
    #        vector_store = Chroma(collection_name=COLLECTION_NAME,
    #                              embedding_function=embeddings,
    #                              persist_directory=DB_DIR)
    #        vector_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    # 3. Build the lexical side from the SAME documents the vector store has:
    #        from langchain_community.retrievers import BM25Retriever
    #        bm25_retriever = BM25Retriever.from_documents(all_docs)
    #        bm25_retriever.k = TOP_K
    # 4. Fuse them with EnsembleRetriever (weighted RRF under the hood):
    #        from langchain.retrievers import EnsembleRetriever
    #        hybrid = EnsembleRetriever(
    #            retrievers=[bm25_retriever, vector_retriever],
    #            weights=[0.5, 0.5],   # start even; tune at kickoff
    #        )
    # 5. For each candidate row:
    #        hits = hybrid.invoke(row.text)
    #    and separately read the vector distance of the top hit for the threshold:
    #        vec_scored = vector_store.similarity_search_with_score(hits[0].page_content, k=1)
    # 6. Classify by distance and print a per-candidate report:
    #        LIKELY DUPLICATE / UNCERTAIN / PROBABLY NEW
    # 7. (Stretch) write a report.csv so the engineer can review in Excel.
    raise NotImplementedError("Fill in during the practice session.")


if __name__ == "__main__":
    main()
