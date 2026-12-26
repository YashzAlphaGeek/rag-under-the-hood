"""Tool catalog + dispatch for the governed agent.

Each tool has:
    - a `name` (what the LLM emits)
    - a `description` (goes into the system prompt)
    - a handler that takes a dict of arguments and returns a dict result

Tool arguments are validated here. Malformed calls get a structured
error back so the agent can correct itself on the next turn, rather
than blowing up the whole run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from chromadb.api.models.Collection import Collection

from . import retrieval

ToolHandler = Callable[[Dict[str, Any], Optional[Collection]], Dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: ToolHandler


# --- handlers -----------------------------------------------------------

def _search(args: Dict[str, Any], collection: Optional[Collection]) -> Dict[str, Any]:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "search requires a non-empty 'query' string"}
    top_k = args.get("top_k", 3)
    if not isinstance(top_k, int) or top_k <= 0:
        return {"error": "'top_k' must be a positive integer"}
    hits = retrieval.search(
        query=query,
        top_k=top_k,
        artifact_type=args.get("artifact_type"),
        project=args.get("project"),
        collection=collection,
    )
    return {"hits": hits, "count": len(hits)}


def _list(args: Dict[str, Any], collection: Optional[Collection]) -> Dict[str, Any]:
    hits = retrieval.list_artifacts(
        artifact_type=args.get("artifact_type"),
        project=args.get("project"),
        collection=collection,
    )
    # List tool output can get verbose; return only the identifying fields.
    summary = [
        {
            "artifact_id": h["artifact_id"],
            "artifact_type": h["artifact_type"],
            "source": h["source"],
            "project": h["project"],
            "asil": h["asil"],
        }
        for h in hits
    ]
    return {"artifacts": summary, "count": len(summary)}


def _get(args: Dict[str, Any], collection: Optional[Collection]) -> Dict[str, Any]:
    artifact_id = args.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        return {"error": "get_artifact requires a non-empty 'artifact_id' string"}
    hit = retrieval.get_artifact(artifact_id.strip(), collection=collection)
    if hit is None:
        return {"error": f"no artifact with id {artifact_id!r}"}
    return hit


# --- catalog ------------------------------------------------------------

TOOLS: List[Tool] = [
    Tool(
        name="search",
        description=(
            "Semantic top-K retrieval. Use when you have a natural-language "
            "question or topic. Args: query (string, required), "
            "artifact_type ('requirement'|'sysml-block'|'standard', optional), "
            "project ('airbag'|'alks'|'cross-cutting', optional), "
            "top_k (int, default 3)."
        ),
        handler=_search,
    ),
    Tool(
        name="list_artifacts",
        description=(
            "Enumerate every artifact matching a metadata filter. Use when "
            "you need the full list of e.g. all airbag requirements. "
            "Args: artifact_type (optional), project (optional). "
            "Returns IDs and metadata only, not text."
        ),
        handler=_list,
    ),
    Tool(
        name="get_artifact",
        description=(
            "Fetch the full text of a specific artifact by its ID. Use "
            "after list_artifacts or search to read a specific chunk in "
            "full. Args: artifact_id (string, required)."
        ),
        handler=_get,
    ),
    Tool(
        name="finish",
        description=(
            "Produce the final answer. Use ONLY once you have gathered "
            "enough evidence. Args: answer (string, required). Every "
            "factual claim in the answer must be followed by "
            "[ARTIFACT-ID] citations drawn from tools you already called. "
            "If the evidence is insufficient, set answer to exactly: "
            '"I cannot determine this from the corpus."'
        ),
        # `finish` has no retrieval work; the agent loop special-cases it.
        handler=lambda args, collection: {
            "answer": args.get("answer", "")
        },
    ),
]

TOOLS_BY_NAME: Dict[str, Tool] = {t.name: t for t in TOOLS}


def tool_catalog_for_prompt() -> str:
    """Render the tool catalog as a plain-text block for the system prompt."""
    return "\n".join(f"- {t.name}: {t.description}" for t in TOOLS)


def execute(
    name: str,
    args: Dict[str, Any],
    collection: Optional[Collection] = None,
) -> Dict[str, Any]:
    """Dispatch a tool call. Returns a dict result (possibly with 'error')."""
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return {
            "error": (
                f"unknown tool {name!r}; available tools are "
                f"{sorted(TOOLS_BY_NAME)}"
            )
        }
    try:
        return tool.handler(args, collection)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
