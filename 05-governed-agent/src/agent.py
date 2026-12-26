"""Governed agent loop.

The design is deliberately tiny:

    1. Build a system prompt that teaches the model the tool catalog
       and the output grammar (one JSON object per turn).
    2. Loop:
       a. Feed the running transcript + the user question to the LLM.
       b. Parse one tool call out of the response.
       c. If it is `finish`, return the answer.
       d. Otherwise execute the tool, record the step in a trace,
          and continue.
    3. Stop when the step budget is exhausted. The agent refuses rather
       than invents.

"Governed" here means three things:

    - Hard step budget (the loop is bounded).
    - Every step recorded in a structured trace (auditable).
    - Any unknown tool / malformed args produces a STRUCTURED error
      back to the model, so the model can correct itself, rather than
      the loop crashing.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from chromadb.api.models.Collection import Collection

from . import tools
from .ollama_client import DEFAULT_MODEL, OllamaOptions, generate

DEFAULT_MAX_STEPS = 8
REFUSAL = "I cannot determine this from the corpus."


SYSTEM_PROMPT = """\
You are a governed engineering assistant with access to tools for \
searching an MBSE / requirements corpus. Follow this protocol strictly:

OUTPUT FORMAT
Every turn, emit EXACTLY ONE JSON object on a single line (no extra \
prose, no code fences). The object has two keys: "tool" and "args".

Example:
{"tool": "search", "args": {"query": "airbag deployment timing", "artifact_type": "requirement"}}

AVAILABLE TOOLS
%(tool_catalog)s

RULES
1. Call tools until you have enough evidence, then call `finish`.
2. NEVER repeat a tool call you have already made. Read the transcript \
before deciding your next move.
3. SysML blocks CITE the requirements they realize INSIDE their text, \
as [REQ-...]. To find which requirements a block covers, call \
get_artifact on that block's ID and read its text.
4. Never invent artifact IDs. Only cite IDs you have seen in tool results.
5. Every factual claim in the final answer must be followed by \
[ARTIFACT-ID] citations.
6. If the evidence you gathered does not answer the question, finish \
with answer exactly "%(refusal)s".
7. You have at most %(max_steps)d tool calls. Plan accordingly.

WORKED EXAMPLE
Question: "Which airbag requirements does SYSML-X cover, and which are missing?"
Good plan:
  1. list_artifacts({"artifact_type": "requirement", "project": "airbag"})
     -> gives the full set of airbag requirement IDs.
  2. get_artifact({"artifact_id": "SYSML-X"})
     -> read the block's text and note which [REQ-...] IDs it cites.
  3. finish with an answer naming the covered IDs and the missing ones.
"""


@dataclass(frozen=True)
class TraceStep:
    step_index: int
    tool: str
    args: Dict[str, Any]
    result: Dict[str, Any]


@dataclass(frozen=True)
class AgentResult:
    question: str
    answer: str
    trace: List[TraceStep] = field(default_factory=list)
    steps_used: int = 0
    budget_exhausted: bool = False


def _system_prompt(max_steps: int) -> str:
    return SYSTEM_PROMPT % {
        "tool_catalog": tools.tool_catalog_for_prompt(),
        "refusal": REFUSAL,
        "max_steps": max_steps,
    }


def _render_trace(trace: List[TraceStep]) -> str:
    """Render the trace as plain text to feed back to the LLM."""
    if not trace:
        return "(no tool calls yet)"
    blocks = []
    for step in trace:
        call = json.dumps({"tool": step.tool, "args": step.args})
        result = json.dumps(step.result, ensure_ascii=False)
        # Trim overlong tool results so we don't blow the context.
        if len(result) > 1500:
            result = result[:1500] + "... (truncated)"
        blocks.append(
            f"Step {step.step_index + 1}:\n  call  : {call}\n  result: {result}"
        )
    return "\n".join(blocks)


def _build_prompt(
    question: str, trace: List[TraceStep], max_steps: int
) -> str:
    return (
        f"{_system_prompt(max_steps)}\n\n"
        f"Question: {question}\n\n"
        f"Transcript so far:\n{_render_trace(trace)}\n\n"
        f"Your next JSON tool call:"
    )


def _find_duplicate(
    trace: List["TraceStep"], tool_name: str, tool_args: Dict[str, Any]
) -> Optional[int]:
    """Return the step index of a prior identical call, or None.

    The current step isn't in the trace yet at the time we call this,
    so the lookup is over strictly earlier steps.
    """
    for prior in trace:
        if prior.tool == tool_name and prior.args == tool_args:
            return prior.step_index
    return None


def _consecutive_dup_nudges(trace: List["TraceStep"]) -> int:
    """Count the trailing streak of duplicate-nudge steps on `trace`."""
    streak = 0
    for step in reversed(trace):
        error = step.result.get("error", "") if isinstance(step.result, dict) else ""
        if "You already called" in error:
            streak += 1
        else:
            break
    return streak


def _first_balanced_object(text: str) -> Optional[str]:
    """Return the first balanced `{...}` substring, or None.

    Walks the string counting braces. Respects string literals and
    escaped quotes so `{"a": "}"} ` is not cut short.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _parse_tool_call(raw: str) -> Dict[str, Any]:
    """Pull the first well-formed JSON object out of an LLM response.

    Models often wrap JSON in prose or code fences; we tolerate both.
    Returns a dict, possibly with keys `tool` and `args`. Raises
    ValueError when nothing parseable is present.
    """
    stripped = raw.strip()
    # Strip markdown code fences if present.
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped).strip()

    # Try the whole thing first.
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Fall back to the first balanced JSON object substring.
    candidate = _first_balanced_object(stripped)
    if candidate:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse a JSON tool call from: {raw!r}")


LLMCaller = Callable[[str], str]


def run_agent(
    question: str,
    collection: Optional[Collection] = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    llm: Optional[LLMCaller] = None,
    model: str = DEFAULT_MODEL,
    options: Optional[OllamaOptions] = None,
) -> AgentResult:
    """Run the governed agent loop for a single question.

    - `collection`: optional ChromaDB collection to execute tools against.
    - `llm`: optional function (prompt -> response) for testing. When
      omitted, calls `ollama_client.generate` with the default model.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    llm = llm or (
        lambda prompt: generate(
            prompt=prompt, model=model, options=options or OllamaOptions()
        )
    )

    trace: List[TraceStep] = []
    for step_index in range(max_steps):
        prompt = _build_prompt(question, trace, max_steps)
        raw = llm(prompt)
        try:
            call = _parse_tool_call(raw)
        except ValueError as exc:
            # Record the parse failure as a step so the trace tells the
            # whole story, and let the next turn try to recover.
            trace.append(
                TraceStep(
                    step_index=step_index,
                    tool="(parse-error)",
                    args={"raw": raw},
                    result={"error": str(exc)},
                )
            )
            continue

        tool_name = call.get("tool", "(missing)")
        tool_args = call.get("args") if isinstance(call.get("args"), dict) else {}

        # Duplicate-call guard: small models love to repeat themselves.
        # Don't run the tool again - feed back a nudge pointing at the
        # earlier result so the model is forced to make progress.
        prior_step = _find_duplicate(trace, tool_name, tool_args)
        if prior_step is not None and tool_name != "finish":
            trace.append(
                TraceStep(
                    step_index=step_index,
                    tool=tool_name,
                    args=tool_args,
                    result={
                        "error": (
                            f"You already called {tool_name} with these exact "
                            f"args at step {prior_step + 1}. Read that result "
                            "and call a DIFFERENT tool or use get_artifact on "
                            "a specific id. Call finish when you have enough "
                            "evidence."
                        ),
                    },
                )
            )
            # Escalation: if the agent is now stuck (two consecutive
            # dup-nudges with no new tool use), bail out of the loop
            # early instead of burning the rest of the budget on noise.
            if _consecutive_dup_nudges(trace) >= 2:
                return AgentResult(
                    question=question,
                    answer=REFUSAL,
                    trace=trace,
                    steps_used=step_index + 1,
                    budget_exhausted=True,
                )
            continue

        if tool_name == "finish":
            trace.append(
                TraceStep(
                    step_index=step_index,
                    tool=tool_name,
                    args=tool_args,
                    result={"answer": tool_args.get("answer", "")},
                )
            )
            return AgentResult(
                question=question,
                answer=tool_args.get("answer", "").strip() or REFUSAL,
                trace=trace,
                steps_used=step_index + 1,
                budget_exhausted=False,
            )

        result = tools.execute(tool_name, tool_args, collection=collection)
        trace.append(
            TraceStep(
                step_index=step_index,
                tool=tool_name,
                args=tool_args,
                result=result,
            )
        )

    # Budget exhausted - refuse rather than invent.
    return AgentResult(
        question=question,
        answer=REFUSAL,
        trace=trace,
        steps_used=max_steps,
        budget_exhausted=True,
    )
