"""Interactive CLI for chunking + reranking.

Run from inside 03-chunking-and-reranking/:
    python -m src.main
"""
from __future__ import annotations

from pathlib import Path
from textwrap import indent
from typing import Callable, Dict

from .chroma_client import get_collection
from .ingest import collection_stats, ingest_file, list_chunks
from .rerank import rerank
from .search import DEFAULT_RERANK_POOL, DEFAULT_TOP_K, vector_search

MODULE_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = MODULE_ROOT / "samples"

MENU = """
========================================================
 Chunking + Reranking - Phase 3
========================================================
 1. Ingest sample ReqIF export  (samples/airbag.reqif)
 2. Ingest sample review notes  (samples/airbag-review.txt)
 3. Ingest a file by path
 4. List stored chunks
 5. Ask - compare vector-only vs reranked side by side
 6. Collection stats
 7. Exit
--------------------------------------------------------
""".rstrip()

EXAMPLES = [
    "within how many milliseconds must the driver airbag deploy?",
    "what did the review say about the 30 ms deadline?",
    "REQ-SAF-0012",
    "driver takeover warning during lane keeping",
]


def _prompt(label: str) -> str:
    return input(f"{label}: ").strip()


def _ingest_path(path: Path) -> None:
    if not path.exists():
        print(f"\nFile not found: {path}")
        return
    print(f"\nIngesting {path} ...")
    chunks = ingest_file(path)
    if not chunks:
        print("  (chunker produced no chunks)")
        return
    print(f"  Produced {len(chunks)} chunks:")
    for c in chunks:
        print(f"    - {c.citation()}")


def action_ingest_reqif() -> None:
    _ingest_path(SAMPLES_DIR / "airbag.reqif")


def action_ingest_review() -> None:
    _ingest_path(SAMPLES_DIR / "airbag-review.txt")


def action_ingest_other() -> None:
    raw = _prompt("Path to file")
    if not raw:
        print("No path entered.")
        return
    _ingest_path(Path(raw))


def action_list() -> None:
    data = list_chunks()
    ids = data["ids"]
    if not ids:
        print("\nCollection is empty. Ingest something first.")
        return
    print(f"\nStored chunks ({len(ids)}):\n")
    for cid, meta in zip(ids, data["metadatas"]):
        meta = meta or {}
        bits = [cid, meta.get("artifact_type", "?"), meta.get("source", "?")]
        if (asil := meta.get("asil")):
            bits.append(f"ASIL {asil}")
        print(f"- {' - '.join(bits)}")


def action_compare() -> None:
    if collection_stats()["count"] == 0:
        print("\nCollection is empty. Ingest something first.")
        return
    print("\nExample queries you can try:")
    for q in EXAMPLES:
        print(f"  - {q}")
    query = _prompt("\nYour query")
    if not query:
        print("No query entered.")
        return

    pool = vector_search(query, pool_size=DEFAULT_RERANK_POOL)
    if not pool:
        print("No results.")
        return

    vector_top = pool[:DEFAULT_TOP_K]
    rerank_top = rerank(query, pool, top_k=DEFAULT_TOP_K)

    print(f'\nQuery: "{query}"')
    print("\n--- Vector-only top-K (cosine distance) ---")
    for rank, c in enumerate(vector_top, start=1):
        print(f"{rank}. [{c.citation()}]  dist={c.vector_distance:.4f}")
        print(indent(c.text, "    "))
        print()

    print("--- Reranked top-K (weighted vector + BM25) ---")
    for rank, r in enumerate(rerank_top, start=1):
        print(
            f"{rank}. [{r.candidate.citation()}]  "
            f"fused={r.fused_score:.4f}  "
            f"(vec_sim={r.vector_similarity:.3f}  "
            f"bm25={r.bm25_normalized:.3f}  "
            f"vec#{r.vector_rank}  bm25#{r.bm25_rank})"
        )
        print(indent(r.text, "    "))
        print()


def action_stats() -> None:
    stats = collection_stats()
    print(f"\nCollection : {stats['name']}")
    print(f"Chunks     : {stats['count']}")


ACTIONS: Dict[str, Callable[[], None]] = {
    "1": action_ingest_reqif,
    "2": action_ingest_review,
    "3": action_ingest_other,
    "4": action_list,
    "5": action_compare,
    "6": action_stats,
}


def run() -> None:
    get_collection()
    while True:
        print(MENU)
        choice = _prompt("Choose an option [1-7]")
        if choice == "7":
            print("Bye - chunks and vectors stay on disk in ./chroma_data.")
            return
        action = ACTIONS.get(choice)
        if action is None:
            print("Invalid choice. Please enter a number from 1 to 7.")
            continue
        try:
            action()
        except Exception as exc:
            print(f"\nUnexpected error: {exc}")


if __name__ == "__main__":
    run()
