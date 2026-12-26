# 04 - Grounded Answers

Phase 4 of `rag-under-the-hood`. The **G** in "Retrieval-Augmented
Generation" finally shows up. Modules 01-03 built the retrieval side
end-to-end. This module adds a local LLM (via **Ollama**) that
synthesises retrieved chunks into a natural-language answer **and
validates that every citation in the answer actually points at a
retrieved chunk**.

Still no frameworks. Still no cloud. The entire LLM integration is
~50 lines in `src/ollama_client.py`.

## What's new vs. earlier modules

| Capability                          | 01 | 02 | 03 | **04** |
| ----------------------------------- | -- | -- | -- | ------ |
| Text -> embedding -> vector DB      | ✓ | ✓ | ✓ | ✓ |
| Semantic retrieval                  | ✓ | ✓ | ✓ | ✓ |
| Metadata filtering + citations      |    | ✓ | ✓ | ✓ |
| Domain chunking + hybrid rerank     |    |    | ✓ |   |
| Augmented prompt construction       |    |    |    | **✓** |
| Local LLM generation (Ollama)       |    |    |    | **✓** |
| **Citation validation**             |    |    |    | **✓** |

## Prerequisites

1. **Ollama installed and running.**
   - Install: <https://ollama.com/download>
   - Start the server: `ollama serve` (keeps running in the background)
2. **Pull the model used by default:**
   ```bash
   ollama pull llama3.2:3b
   ```
   ~2 GB; runs comfortably on a laptop CPU. You can swap this for any
   other instruct-tuned model Ollama supports by overriding
   `DEFAULT_MODEL` in `src/ollama_client.py`.

## Installation

```bash
cd 04-grounded-answers
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

New dependency vs. earlier modules: `requests`, for the thin HTTP call
to the local Ollama server.

## Running

```bash
python -m src.main
```

Menu:

```
 1. Ingest sample MBSE corpus
 2. Ask a question (retrieve + generate + validate citations)
 3. Show the last augmented prompt
 4. Collection stats
 5. Exit
```

Recommended first-run order: `1 -> 4 -> 2 -> 3`.

## The augmented prompt

Option 3 dumps the exact prompt the CLI just sent to Ollama. That
prompt is the whole user-visible contract with the LLM, so it's worth
seeing. Simplified shape:

```
<system instructions: cite every claim with [ARTIFACT-ID], refuse if
 the context does not answer the question, keep it concise>

Context:
--- [REQ-SAF-0012] (requirement - DOORS / Airbag) ---
The driver airbag shall deploy within 30 milliseconds...

--- [REQ-SAF-0045] (requirement - DOORS / Airbag) ---
The Airbag Control Unit shall perform self-diagnosis every 100 ms...

Question: within how many milliseconds must the driver airbag deploy,
and what component issues the command?

Answer:
```

The system instructions pin down *behaviour*; the context block gives
the model the *material* to draw on; the question is placed last so the
model acts on the most recent thing it read. No framework needed.

## Citation validation

Every answer goes through a tiny validator that:

1. Regex-extracts every `[ARTIFACT-ID]` token the model emitted.
2. Sorts them into **supported** (matches an ID that was in the
   retrieved context) vs. **unsupported** (model invented or mis-typed
   an ID).

Example output:

```
--- Citation validation ---
  found=3 unique=2 supported=2 unsupported=0
  supported   : ['REQ-SAF-0012', 'SYSML-AIRBAG-ACU']

  fully grounded? YES
```

An answer is only `fully_grounded` if it (a) contains citations and (b)
every one of them is supported. A compliance-strict caller can refuse
to show any answer where this flag is `False`.

## Why this is the interesting phase

Everything before this returned *chunks*. An engineer still had to
read them. This module returns a *drafted answer* that is:

- **Explicitly cited** - every claim points back to an artifact ID.
- **Verifiable** - the validator catches hallucinated citations.
- **Grounded** - the system prompt forbids outside knowledge.

The failure modes are also where the interesting trade-offs are:

- Model cites an ID that wasn't retrieved → `unsupported` → the caller
  can retry with a wider top-K, switch metric, or just refuse.
- Model refuses to answer → the retrieval didn't surface enough signal
  → tune your chunker / reranker / Top-K (Phase 3 is about this).
- Model paraphrases the context without citing → system-prompt wording
  isn't strict enough → tighten the instructions.

## Running the tests

```bash
pytest
```

Unit tests (prompt construction, citation parsing + validation,
monkeypatched Ollama HTTP client) run anywhere. The end-to-end test
that actually calls Ollama is **auto-skipped** when the server is not
reachable or the model is not pulled - so `pytest` passes on a CI box
with no LLM installed.

## What's next

- **Phase 5** - a governed retrieval-backed agent on top of this
  module: the agent decides *when* to retrieve, chooses artifact type
  filters, and performs multi-step actions (e.g. find all airbag
  requirements → check which are cited by a Cameo block → flag the
  gaps). Reuses everything shipped in 01-04.

---

> **Scope note:** The citation validator only checks that cited IDs
> appear in the retrieved context. It does NOT verify that each
> sentence's *content* is actually derivable from the cited chunk -
> that's a deeper grounding check (NLI-based or LLM-as-judge) and
> belongs to a later phase.
