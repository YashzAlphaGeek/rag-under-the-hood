"""Interactive CLI for the MBSE RAG module.

Run from inside 02-mbse-requirements/:
    python -m src.main
"""
from __future__ import annotations

from textwrap import indent
from typing import Callable, Dict, Optional

from .artifacts import MBSE_CORPUS
from .chroma_client import get_collection
from .corpus import collection_stats, ingest_corpus, list_artifacts
from .search import DEFAULT_TOP_K, search

MENU = """
========================================================
 MBSE RAG - Semantic retrieval over engineering artifacts
========================================================
 1. Ingest sample MBSE corpus
 2. List stored artifacts
 3. Ask an engineering question
 4. Ask, filtered by artifact type (requirement, sysml-block,
    arxml-swc, standard)
 5. Ask, filtered by project (airbag, alks, powertrain,
    infotainment, cross-cutting)
 6. Show collection statistics
 7. Exit
--------------------------------------------------------
""".rstrip()

EXAMPLE_QUESTIONS = [
    "within how many milliseconds must the driver airbag deploy?",
    "which component maintains lane centering at highway speeds?",
    "which standard requires allocation of technical safety requirements to architecture?",
    "how does the airbag ECU detect squib circuit faults?",
    "what talks to the EPS controller for steering torque?",
]


def _prompt(label: str) -> str:
    return input(f"{label}: ").strip()


def _render_hits(query: str, hits) -> None:
    if not hits:
        print("No results. Is the corpus ingested (option 1)?")
        return
    print(
        f'\nTop {len(hits)} matches for: "{query}"'
        "\n(lower distance = closer in meaning)\n"
    )
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.citation()}]")
        print(f"   distance   : {hit.distance:.4f}")
        print(f"   similarity : {hit.similarity:.4f}")
        print(indent(hit.text, "   "))
        print()


def action_ingest() -> None:
    print("\nIngesting MBSE sample corpus (upsert - no duplicates)...")
    total = ingest_corpus()
    print(f"Done. Collection now holds {total} artifacts.")


def action_list() -> None:
    data = list_artifacts()
    if not data["ids"]:
        print("\nCollection is empty. Run option 1 first.")
        return
    print(f"\nStored artifacts ({len(data['ids'])}):\n")
    for doc_id, meta in zip(data["ids"], data["metadatas"]):
        meta = meta or {}
        asil = f" - ASIL {meta['asil']}" if meta.get("asil") else ""
        print(
            f"- [{doc_id}]  {meta.get('artifact_type', '?')} "
            f"- {meta.get('source', '?')}{asil}"
        )


def _ask(filter_label: Optional[str], filter_value: Optional[str]) -> None:
    if collection_stats()["count"] == 0:
        print("\nCollection is empty. Run option 1 first.")
        return
    print("\nExample questions you can try:")
    for q in EXAMPLE_QUESTIONS:
        print(f"  - {q}")
    query = _prompt("\nEnter your engineering question")
    if not query:
        print("No question entered.")
        return

    kwargs = {}
    if filter_label == "artifact_type" and filter_value:
        kwargs["artifact_type"] = filter_value
    if filter_label == "project" and filter_value:
        kwargs["project"] = filter_value

    hits = search(query, top_k=DEFAULT_TOP_K, **kwargs)
    _render_hits(query, hits)


def action_ask() -> None:
    _ask(None, None)


def action_ask_by_type() -> None:
    value = _prompt(
        "Restrict to artifact_type "
        "(requirement | sysml-block | arxml-swc | standard)"
    )
    if not value:
        print("No filter entered.")
        return
    _ask("artifact_type", value)


def action_ask_by_project() -> None:
    value = _prompt(
        "Restrict to project "
        "(airbag | alks | powertrain | infotainment | cross-cutting)"
    )
    if not value:
        print("No filter entered.")
        return
    _ask("project", value)


def action_stats() -> None:
    stats = collection_stats()
    print(f"\nCollection : {stats['name']}")
    print(f"Artifacts  : {stats['count']}")
    print(f"Sample set : {len(MBSE_CORPUS)} bundled artifacts available via option 1")


ACTIONS: Dict[str, Callable[[], None]] = {
    "1": action_ingest,
    "2": action_list,
    "3": action_ask,
    "4": action_ask_by_type,
    "5": action_ask_by_project,
    "6": action_stats,
}


def run() -> None:
    get_collection()  # warm up client + model download on first run
    while True:
        print(MENU)
        choice = _prompt("Choose an option [1-7]")
        if choice == "7":
            print("Bye - your corpus stays on disk in ./chroma_data.")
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
