# 05 - Governed Agent

Phase 5 of `rag-under-the-hood`. The final module. Modules 01-04 built
the retrieval primitives and a single-call grounded generator. This
one wires them up to a **governed agent** - an LLM loop that decides
*which* tool to call, *when* to stop, and *whether to refuse*, over a
bounded step budget, with a full trace every step of the way.

Still Ollama. Still ~50 lines of LLM integration. The agent loop
itself is one function in `src/agent.py`.

## Why "governed"?

Three things, each enforced by code (not by prompt hopes):

1. **Hard step budget.** The loop stops after N tool calls, no matter
   what the model wants. Default: 6.
2. **Structured trace.** Every step is recorded as `(tool, args,
   result)`. The trace is the audit log.
3. **Fail-closed refusal.** When the budget is exhausted or the
   evidence is insufficient, the agent emits the exact refusal
   sentence `"I cannot determine this from the corpus."` rather than
   confabulating.

Governed means the agent is *bounded, auditable, and honest about
not knowing*. All three matter in safety-critical engineering work.

## The headline scenario

> *"Which airbag requirements are realized by the ACU SysML block,
> and which are missing?"*

A single retrieval can't answer this. The agent has to:

1. Enumerate every airbag requirement (`list_artifacts`).
2. Read the ACU SysML block's text (`get_artifact`).
3. Cross-reference the IDs the ACU block cites against the full list.
4. Report the gaps.

The corpus is designed so step 2 returns text that literally contains
`[REQ-SAF-0012]` and `[REQ-SAF-0045]`, giving the agent evidence it
can cite. Requirements `REQ-SAF-0046` (passenger airbag) and
`REQ-SAF-0047` (crash sensor redundancy) are covered by *other*
SysML blocks in the corpus, so the correct answer surfaces a real
gap in the ACU block.

## Tool catalog

The agent sees exactly four tools:

| Tool              | Purpose |
| ----------------- | ------- |
| `search`          | Semantic top-K retrieval, with optional `artifact_type` and `project` filters. |
| `list_artifacts`  | Enumerate every matching artifact (IDs + metadata only, no text). |
| `get_artifact`    | Fetch the full text of a specific artifact by `artifact_id`. |
| `finish`          | Produce the final answer with `[ARTIFACT-ID]` citations. |

Each tool's description (what the LLM reads) is defined once in
`src/tools.py` and rendered into the system prompt. Malformed tool
calls return a structured `{"error": "..."}` back to the model, so
the agent can self-correct on the next turn.

## The agent loop

The full loop is tiny:

```python
for step_index in range(max_steps):
    prompt = build_prompt(question, trace, max_steps)
    raw = llm(prompt)
    call = parse_tool_call(raw)         # tolerant JSON parse
    if call["tool"] == "finish":
        return answer + trace
    result = tools.execute(call["tool"], call["args"])
    trace.append(TraceStep(...))
return refusal + trace                  # budget exhausted
```

There is no framework underneath this. The LLM emits one JSON object
per turn; we parse it, execute the tool, feed the result back into
the next turn's prompt. That's it.

## Prerequisites

Same as module 04:

1. Ollama installed and running (`ollama serve`).
2. `ollama pull qwen2.5:3b` (or change `DEFAULT_MODEL` in
   `src/ollama_client.py`).

## Installation

```bash
cd 05-governed-agent
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Running

```bash
python -m src.main
```

Menu:

```
 1. Ingest sample MBSE corpus
 2. Ask a multi-step question
 3. Show the last agent trace
 4. Collection stats
 5. Exit
```

Recommended first-run order: `1 -> 4 -> 2 -> 3`.

### Example trace

A typical run of the headline scenario looks like:

```
Step 1: call = {"tool": "list_artifacts", "args": {"artifact_type": "requirement", "project": "airbag"}}
         result = {"artifacts": [...4 ids...], "count": 4}
Step 2: call = {"tool": "get_artifact", "args": {"artifact_id": "SYSML-AIRBAG-ACU"}}
         result = {"artifact_id": "SYSML-AIRBAG-ACU", "text": "... Realizes [REQ-SAF-0012] and [REQ-SAF-0045] ..."}
Step 3: call = {"tool": "finish", "args": {"answer": "The ACU realizes [REQ-SAF-0012] and [REQ-SAF-0045]. [REQ-SAF-0046] and [REQ-SAF-0047] are not covered by this block."}}

Final answer:
  The ACU realizes [REQ-SAF-0012] and [REQ-SAF-0045]. [REQ-SAF-0046]
  and [REQ-SAF-0047] are not covered by this block.
```

## Why this is the interesting phase

Phases 01-04 answered *"what is this question about?"* in one shot.
This phase answers *"what work do I have to do to answer this?"* in
multiple steps.

The design trade-offs worth staring at:

- **Step budget.** Too low and the agent can't gather enough
  evidence. Too high and a sloppy model wanders. Six is a reasonable
  default for a 3B model.
- **Tool granularity.** `list_artifacts` returns IDs only; the agent
  has to decide which to `get_artifact` on. Finer-grained tools mean
  more steps but less wasted context.
- **Error surface.** Every tool error becomes a plain-text result the
  LLM sees on the next turn. The model can correct a bad ID without
  the loop crashing.
- **Refusal.** Explicit, exact-text refusal. A compliance-strict
  caller can match on it.

## Testing

```bash
pytest
```

- `test_tools.py` - unit tests for every tool against a real tmp
  collection.
- `test_agent.py` - loop tests with a *scripted* fake LLM, so tool
  flow, parse errors, budget exhaustion, and refusals are fully
  deterministic.
- `test_end_to_end.py` - real Ollama, loose assertion (the agent
  must invoke at least one retrieval tool before finishing).
  Auto-skipped when Ollama is unreachable.

## Scope

- Reuses the retrieval primitives from modules 01-04 - no reimplementation.
- Deliberately no persistent memory across questions. Each question
  is an independent run with its own trace.
- No external tools beyond retrieval. A real-world agent would also
  get `write_to_doors`, `open_cameo_model`, etc. - those belong to
  the integration layer, not the RAG core.

---

> **Scope reminder:** This phase closes the roadmap - the four
> previous modules plus this one together give you a complete,
> framework-free, Ollama-backed RAG system targeting MBSE /
> requirements artifacts. Everything from `[REQ-SAF-0012] shall
> deploy within 30 ms` to *"and here's which SysML block realizes it"*
> is accounted for in code you can read in one sitting.
