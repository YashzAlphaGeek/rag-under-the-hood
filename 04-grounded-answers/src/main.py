"""Interactive CLI for the grounded-answers module.

Run from inside 04-grounded-answers/:
    python -m src.main
"""
from __future__ import annotations

from textwrap import indent
from typing import Callable, Dict

from .answer import answer_question
from .chroma_client import get_collection
from .corpus import CORPUS
from .ollama_client import DEFAULT_MODEL, OllamaError
from .retrieval import ingest_corpus

MENU = """
========================================================
 Grounded Answers (Phase 4) - RAG with local LLM
 Model : {model}
========================================================
 1. Ingest sample MBSE corpus
 2. Ask a question (retrieve + generate + validate citations)
 3. Show the last augmented prompt
 4. Collection stats
 5. Exit
--------------------------------------------------------
""".rstrip()

EXAMPLES = [
    "within how many milliseconds must the driver airbag deploy, and what component issues the command?",
    "how does the Airbag Control Unit detect squib circuit faults?",
    "what does ISO 26262 say about allocating technical safety requirements?",
    "how does the lane keeping system know when the driver wants to take over?",
]


_last_prompt: str = ""


def _prompt(label: str) -> str:
    return input(f"{label}: ").strip()


def action_ingest() -> None:
    print("\nIngesting sample MBSE corpus (upsert - no duplicates)...")
    total = ingest_corpus()
    print(f"Done. Collection now holds {total} artifacts.")


def action_ask() -> None:
    global _last_prompt
    coll = get_collection()
    if coll.count() == 0:
        print("\nCollection is empty. Run option 1 first.")
        return
    print("\nExample questions you can try:")
    for q in EXAMPLES:
        print(f"  - {q}")
    question = _prompt("\nYour question")
    if not question:
        print("No question entered.")
        return

    print("\nRetrieving context + generating...")
    try:
        result = answer_question(question, collection=coll)
    except OllamaError as exc:
        print(f"\nLLM call failed: {exc}")
        print("Make sure Ollama is running (`ollama serve`) and the model is pulled.")
        return

    _last_prompt = result.prompt

    print(f'\nQuestion: "{result.question}"')
    print(f"\nRetrieved context ({len(result.retrieved)} chunks):")
    for rank, chunk in enumerate(result.retrieved, start=1):
        print(f"  {rank}. {chunk.citation_label()}  dist={chunk.distance:.4f}")

    print("\n--- Answer ---")
    print(indent(result.answer_text, "  "))

    report = result.citations
    print("\n--- Citation validation ---")
    if not report.unique:
        print("  WARNING: the answer contains no citations.")
    else:
        print(
            f"  found={len(report.found)} unique={len(report.unique)} "
            f"supported={len(report.supported)} unsupported={len(report.unsupported)}"
        )
        if report.supported:
            print(f"  supported   : {sorted(report.supported)}")
        if report.unsupported:
            print(
                f"  unsupported : {sorted(report.unsupported)}  "
                "<- NOT in retrieved context (hallucinated citation)"
            )
    print(
        f"\n  fully grounded? {'YES' if report.is_fully_grounded else 'NO'}"
    )


def action_show_prompt() -> None:
    if not _last_prompt:
        print("\nNo prompt yet - ask a question first (option 2).")
        return
    print("\n--- Last augmented prompt sent to Ollama ---\n")
    print(_last_prompt)


def action_stats() -> None:
    coll = get_collection()
    print(f"\nCollection : {coll.name}")
    print(f"Artifacts  : {coll.count()}")
    print(f"Sample set : {len(CORPUS)} bundled artifacts")
    print(f"LLM model  : {DEFAULT_MODEL} (via local Ollama)")


ACTIONS: Dict[str, Callable[[], None]] = {
    "1": action_ingest,
    "2": action_ask,
    "3": action_show_prompt,
    "4": action_stats,
}


def run() -> None:
    get_collection()
    while True:
        print(MENU.format(model=DEFAULT_MODEL))
        choice = _prompt("Choose an option [1-5]")
        if choice == "5":
            print("Bye - your corpus stays on disk in ./chroma_data.")
            return
        action = ACTIONS.get(choice)
        if action is None:
            print("Invalid choice. Please enter a number from 1 to 5.")
            continue
        try:
            action()
        except Exception as exc:
            print(f"\nUnexpected error: {exc}")


if __name__ == "__main__":
    run()
