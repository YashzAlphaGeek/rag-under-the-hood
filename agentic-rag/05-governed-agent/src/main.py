"""Interactive CLI for the governed-agent module.

Run from inside 05-governed-agent/:
    python -m src.main
"""
from __future__ import annotations

import json
from textwrap import indent
from typing import Callable, Dict, Optional

from .agent import AgentResult, DEFAULT_MAX_STEPS, run_agent
from .chroma_client import get_collection
from .corpus import CORPUS
from .ollama_client import DEFAULT_MODEL, OllamaError
from .retrieval import ingest_corpus

MENU = """
========================================================
 Governed Agent (Phase 5) - RAG tools + LLM reasoning
 Model : {model}   Max steps: {max_steps}
========================================================
 1. Ingest sample MBSE corpus
 2. Ask a multi-step question
 3. Show the last agent trace
 4. Collection stats
 5. Exit
--------------------------------------------------------
""".rstrip()

EXAMPLES = [
    "which airbag requirements are realized by the ACU SysML block, and which are missing?",
    "which requirements does the passenger airbag controller realize?",
    "list every airbag requirement and tell me which SysML block covers it",
]


_last_result: Optional[AgentResult] = None


def _prompt(label: str) -> str:
    return input(f"{label}: ").strip()


def action_ingest() -> None:
    print("\nIngesting sample MBSE corpus (upsert - no duplicates)...")
    total = ingest_corpus()
    print(f"Done. Collection now holds {total} artifacts.")


def _render_trace(result: AgentResult) -> None:
    for step in result.trace:
        call = json.dumps({"tool": step.tool, "args": step.args}, indent=0)
        snippet = json.dumps(step.result, ensure_ascii=False)
        if len(snippet) > 400:
            snippet = snippet[:400] + "... (truncated)"
        print(f"  Step {step.step_index + 1}: call = {call}")
        print(f"            result = {snippet}")


def action_ask() -> None:
    global _last_result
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

    print("\nRunning governed agent (max {} steps)...".format(DEFAULT_MAX_STEPS))
    try:
        result = run_agent(question, collection=coll)
    except OllamaError as exc:
        print(f"\nLLM call failed: {exc}")
        print("Make sure Ollama is running and the model is pulled.")
        return

    _last_result = result

    print(f'\nQuestion: "{result.question}"')
    print(
        f"Steps used: {result.steps_used} / {DEFAULT_MAX_STEPS}   "
        f"budget_exhausted: {result.budget_exhausted}"
    )
    print("\n--- Trace ---")
    _render_trace(result)

    print("\n--- Final answer ---")
    print(indent(result.answer, "  "))


def action_show_trace() -> None:
    if _last_result is None:
        print("\nNo trace yet - ask a question first (option 2).")
        return
    _render_trace(_last_result)


def action_stats() -> None:
    coll = get_collection()
    print(f"\nCollection : {coll.name}")
    print(f"Artifacts  : {coll.count()}")
    print(f"Sample set : {len(CORPUS)} bundled artifacts")
    print(f"LLM model  : {DEFAULT_MODEL} (via local Ollama)")
    print(f"Max steps  : {DEFAULT_MAX_STEPS}")


ACTIONS: Dict[str, Callable[[], None]] = {
    "1": action_ingest,
    "2": action_ask,
    "3": action_show_trace,
    "4": action_stats,
}


def run() -> None:
    get_collection()
    while True:
        print(MENU.format(model=DEFAULT_MODEL, max_steps=DEFAULT_MAX_STEPS))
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
