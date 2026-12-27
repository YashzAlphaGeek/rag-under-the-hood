"""Check new SysML candidate requirements from Excel for semantic
duplicates against the Cameo corpus already indexed in ChromaDB.

Hybrid retrieval via LangChain's EnsembleRetriever:

    BM25Retriever       : lexical scorer; nails exact tokens like
                          DTC-B1620, ACU-A3, GearState.
    Chroma.as_retriever : dense/vector scorer; nails paraphrases.
    EnsembleRetriever   : fuses both via reciprocal-rank-fusion so
                          either signal can win on its own turf.

Each candidate ends up labelled LIKELY DUPLICATE / UNCERTAIN / PROBABLY
NEW by thresholding the cosine distance between the candidate and the
hybrid top-1 match. Report lands on the console AND as report.csv for
the reviewer to triage in Excel.

References
----------
Hybrid retrieval / RAG survey:
    Gao et al., "Retrieval-Augmented Generation for Large Language
    Models: A Survey" (2023/2024). https://arxiv.org/abs/2312.10997
BM25 / Okapi (the lexical scorer BM25Retriever wraps):
    Robertson & Zaragoza, "The Probabilistic Relevance Framework:
    BM25 and Beyond" (Foundations and Trends in IR, 2009).
    https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
Reciprocal Rank Fusion (what EnsembleRetriever uses internally):
    Cormack, Clarke, Buettcher, "Reciprocal Rank Fusion outperforms
    Condorcet and individual Rank Learning Methods" (SIGIR 2009).
    https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
LangChain EnsembleRetriever:
    https://python.langchain.com/docs/how_to/ensemble_retriever/
    https://github.com/langchain-ai/langchain
rank_bm25 (what BM25Retriever calls into):
    https://github.com/dorianbrown/rank_bm25
ChromaDB:
    https://docs.trychroma.com/
    https://github.com/chroma-core/chroma
Books:
    "Hands-On Large Language Models" - Alammar & Grootendorst
    (O'Reilly, 2024). Chapter on hybrid search + reranking.
    https://github.com/HandsOnLLM/Hands-On-Large-Language-Models
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

# ---- paths & config -----------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CANDIDATES_PATH = BASE_DIR / "data" / "new_candidates.xlsx"
REPORT_PATH = BASE_DIR / "report.csv"
DB_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "cameo_requirements"
EMBEDDING_MODEL = "nomic-embed-text"

TOP_K = 3

# Cosine distance thresholds. Lower = more similar. Tuned for
# nomic-embed-text + this corpus; retune for your own data.
DUPLICATE_THRESHOLD = 0.30   # < this -> LIKELY DUPLICATE
UNCERTAIN_THRESHOLD = 0.50   # < this -> UNCERTAIN; else -> PROBABLY NEW

# BM25 vs vector weight in the EnsembleRetriever. Favour BM25 slightly
# because codes / IDs are high-signal here.
ENSEMBLE_WEIGHTS = [0.5, 0.5]

LABEL_DUP = "LIKELY DUPLICATE"
LABEL_UNK = "UNCERTAIN"
LABEL_NEW = "PROBABLY NEW"

REQUIRED_CANDIDATE_COLUMNS = {"candidate_id", "text"}


# ---- data types ---------------------------------------------------------

@dataclass(frozen=True)
class Verdict:
    candidate_id: str
    candidate_text: str
    best_match_id: str
    best_match_text: str
    distance: float
    label: str


# ---- pure logic (no I/O) ------------------------------------------------

def classify(distance: float) -> str:
    """Bucket a cosine distance into one of the three verdict labels."""
    if distance < DUPLICATE_THRESHOLD:
        return LABEL_DUP
    if distance < UNCERTAIN_THRESHOLD:
        return LABEL_UNK
    return LABEL_NEW


# ---- I/O --------------------------------------------------------------

def load_candidates(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")
    df = pd.read_excel(path, engine="openpyxl")
    missing = REQUIRED_CANDIDATE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Candidates file missing required columns: {sorted(missing)}"
        )
    return df


def load_stored_documents(vector_store: Chroma) -> List[Document]:
    """Reconstruct Document objects for every item already in the store.

    BM25Retriever needs the raw documents; it cannot read them out of
    ChromaDB on its own.
    """
    stored = vector_store.get()
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]


def build_hybrid_retriever(
    vector_store: Chroma, all_docs: List[Document]
) -> EnsembleRetriever:
    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = TOP_K
    vec = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    return EnsembleRetriever(retrievers=[bm25, vec], weights=ENSEMBLE_WEIGHTS)


def _distance_for(target: Document, scored: List) -> Optional[float]:
    """Find the cosine distance of `target` within an (doc, score) list."""
    for doc, dist in scored:
        if doc.page_content == target.page_content:
            return float(dist)
    return None


# ---- core check --------------------------------------------------------

def check_one(
    candidate_id: str,
    candidate_text: str,
    hybrid: EnsembleRetriever,
    vector_store: Chroma,
) -> Verdict:
    """Classify a single candidate against the indexed corpus."""
    hybrid_hits = hybrid.invoke(candidate_text)
    scored = vector_store.similarity_search_with_score(candidate_text, k=TOP_K)

    if not hybrid_hits and not scored:
        return Verdict(
            candidate_id=candidate_id,
            candidate_text=candidate_text,
            best_match_id="",
            best_match_text="",
            distance=float("inf"),
            label=LABEL_NEW,
        )

    # Prefer hybrid's choice (it combines both signals). If we cannot
    # locate the hybrid top in the vector-scored list, fall back to the
    # vector top so we still report a defensible distance.
    if hybrid_hits:
        best_doc = hybrid_hits[0]
        dist = _distance_for(best_doc, scored)
        if dist is None:
            # Hybrid top wasn't in the vector top-K pool -> re-measure.
            re_scored = vector_store.similarity_search_with_score(
                best_doc.page_content, k=1
            )
            dist = _distance_for(best_doc, re_scored) if re_scored else float("inf")
    else:
        best_doc, dist = scored[0]

    return Verdict(
        candidate_id=candidate_id,
        candidate_text=candidate_text,
        best_match_id=best_doc.metadata.get("req_id", ""),
        best_match_text=best_doc.page_content,
        distance=float(dist) if dist is not None else float("inf"),
        label=classify(float(dist) if dist is not None else float("inf")),
    )


def check(candidates: pd.DataFrame, vector_store: Chroma) -> List[Verdict]:
    all_docs = load_stored_documents(vector_store)
    if not all_docs:
        raise RuntimeError(
            "The ChromaDB collection is empty. Run `python ingest_cameo.py` first."
        )
    hybrid = build_hybrid_retriever(vector_store, all_docs)
    verdicts: List[Verdict] = []
    for row in candidates.itertuples(index=False):
        verdicts.append(
            check_one(
                candidate_id=str(row.candidate_id),
                candidate_text=str(row.text),
                hybrid=hybrid,
                vector_store=vector_store,
            )
        )
    return verdicts


# ---- reporting ---------------------------------------------------------

def _truncate(text: str, width: int = 110) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


def print_report(verdicts: List[Verdict]) -> None:
    print()
    print("=" * 78)
    print(" DUPLICATE CHECK REPORT ")
    print("=" * 78)
    for v in verdicts:
        print(f"\n[{v.label:16s}]  {v.candidate_id}   (distance {v.distance:.4f})")
        print(f"  candidate : {_truncate(v.candidate_text)}")
        if v.best_match_id:
            print(f"  best match: {v.best_match_id}")
            print(f"              {_truncate(v.best_match_text)}")
        else:
            print(f"  best match: (none)")
    counts = {}
    for v in verdicts:
        counts[v.label] = counts.get(v.label, 0) + 1
    print()
    print("-" * 78)
    summary = "   ".join(
        f"{label}: {counts.get(label, 0)}" for label in (LABEL_DUP, LABEL_UNK, LABEL_NEW)
    )
    print(f" Summary  |  {summary}")
    print("-" * 78)


def write_report(verdicts: List[Verdict], path: Path) -> None:
    rows = []
    for v in verdicts:
        row = asdict(v)
        row["distance"] = round(row["distance"], 4) if row["distance"] != float("inf") else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


# ---- CLI --------------------------------------------------------------

def main() -> int:
    try:
        candidates = load_candidates(CANDIDATES_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded {len(candidates)} candidates from {CANDIDATES_PATH}")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )
    try:
        verdicts = check(candidates, vector_store)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print_report(verdicts)
    write_report(verdicts, REPORT_PATH)
    print(f"\nReport written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
