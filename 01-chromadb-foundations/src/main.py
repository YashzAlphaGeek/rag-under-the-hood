"""Interactive CLI for the 01-chromadb-foundations module.

Run:
    python -m src.main
from inside the 01-chromadb-foundations/ directory.
"""
from __future__ import annotations

from textwrap import indent
from typing import Callable, Dict

from .chroma_client import get_collection
from .embeddings import (
    EmbeddingPreview,
    generate_embedding,
    inspect_stored_embedding,
    list_stored_ids,
)
from .ingestion import (
    SAMPLE_DOCUMENTS,
    collection_stats,
    ingest_sample_documents,
    list_documents,
)
from .retrieval import DEFAULT_TOP_K, search

MENU = """
========================================================
 ChromaDB Foundations - Interactive CLI
========================================================
 1. Ingest sample documents
 2. View stored documents
 3. Generate an embedding (custom text)
 4. Inspect a stored embedding
 5. Search documents (semantic search)
 6. Show collection statistics
 7. Exit
--------------------------------------------------------
""".rstrip()


def _prompt(label: str) -> str:
    return input(f"{label}: ").strip()


def _print_embedding(preview: EmbeddingPreview) -> None:
    print(f"\nText           : {preview.text}")
    print(f"Dimensions     : {preview.dimensions}")
    print(f"First 10 values: {[round(v, 6) for v in preview.first_values]}")
    print(
        "\n(Only the first 10 of "
        f"{preview.dimensions} values are shown - the full vector lives in-memory.)"
    )


# --- menu actions --------------------------------------------------------

def action_ingest() -> None:
    print("\nIngesting sample documents (upsert - no duplicates)...")
    total = ingest_sample_documents()
    print(f"Done. Collection now holds {total} documents.")


def action_view_documents() -> None:
    data = list_documents()
    if not data["ids"]:
        print("\nCollection is empty. Run option 1 first.")
        return
    print(f"\nStored documents ({len(data['ids'])}):\n")
    for doc_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        category = (meta or {}).get("category", "-")
        print(f"- [{doc_id}] ({category})")
        print(indent(text, "    "))
        print()


def action_generate_embedding() -> None:
    text = _prompt("Enter text to embed")
    if not text:
        print("No text entered.")
        return
    preview = generate_embedding(text)
    _print_embedding(preview)


def action_inspect_stored() -> None:
    ids = list_stored_ids()
    if not ids:
        print("\nCollection is empty. Run option 1 first.")
        return
    print("\nStored document IDs:")
    for i, doc_id in enumerate(ids, start=1):
        print(f"  {i}. {doc_id}")
    choice = _prompt("Enter document ID to inspect")
    if not choice:
        print("No ID entered.")
        return
    try:
        preview = inspect_stored_embedding(choice)
    except KeyError as exc:
        print(f"Error: {exc}")
        return
    _print_embedding(preview)


def action_search() -> None:
    stats = collection_stats()
    if stats["count"] == 0:
        print("\nCollection is empty. Run option 1 first.")
        return
    query = _prompt("Enter a natural-language question")
    if not query:
        print("No query entered.")
        return
    results = search(query, top_k=DEFAULT_TOP_K)
    if not results:
        print("No results.")
        return
    print(f"\nTop {len(results)} matches (lower distance = closer in meaning):\n")
    for rank, r in enumerate(results, start=1):
        print(f"{rank}. id={r.doc_id}")
        print(f"   distance   : {r.distance:.4f}")
        print(f"   similarity : {r.similarity:.4f}  (1 - distance, cosine space)")
        print(indent(r.text, "   "))
        print()


def action_stats() -> None:
    stats = collection_stats()
    print(f"\nCollection : {stats['name']}")
    print(f"Documents  : {stats['count']}")
    print(f"Sample set : {len(SAMPLE_DOCUMENTS)} built-in docs available via option 1")


# --- main loop -----------------------------------------------------------

ACTIONS: Dict[str, Callable[[], None]] = {
    "1": action_ingest,
    "2": action_view_documents,
    "3": action_generate_embedding,
    "4": action_inspect_stored,
    "5": action_search,
    "6": action_stats,
}


def run() -> None:
    # Warm up the client/collection once so model download happens up-front.
    get_collection()
    while True:
        print(MENU)
        choice = _prompt("Choose an option [1-7]")
        if choice == "7":
            print("Bye - your data stays on disk in ./chroma_data.")
            return
        action = ACTIONS.get(choice)
        if action is None:
            print("Invalid choice. Please enter a number from 1 to 7.")
            continue
        try:
            action()
        except Exception as exc:  # beginner-friendly: never crash the menu
            print(f"\nUnexpected error: {exc}")


if __name__ == "__main__":
    run()
