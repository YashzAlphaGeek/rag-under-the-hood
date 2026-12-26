# Practice: Excel -> Cameo requirement duplicate check

Status: **planning** (code will land here in a later session).

## Use case

> Before creating a new SysML requirement from Excel, search the
> existing Cameo model for semantically similar requirements and
> report possible duplicates.

The scenario: a systems engineer has an Excel sheet of candidate
requirements (new intake, change request, migration from another
tool). Each row might already exist in the Cameo model under slightly
different wording - but a keyword search won't catch it. We want a
fast semantic check *before* the requirements get imported, so the
engineer can merge or reject duplicates up front instead of cleaning
them up later.

## Why this is interesting

- **Duplicate requirements are the #1 hygiene problem** in large
  Cameo/DOORS models - they fragment traceability, bloat reviews,
  and hide inconsistencies.
- **Keyword search already fails at scale.** Two requirements worded
  by different authors (*"deployment within 30 ms"* vs *"activation
  under 30 milliseconds"*) look the same semantically but share zero
  high-signal tokens.
- **Vector similarity + a threshold** solves this in ~100 lines. No
  LLM needed, no reranking yet - this is a pure retrieval problem.

## Flow (proposed)

```
Excel (candidates)          Cameo requirements (existing)
    │                                │
    │ pandas                         │ one-time export: SysML -> text
    ▼                                ▼
Per-row text              Embedding model (same on both sides)
    │                                │
    ▼                                ▼
Query embedding      <----->   Vector store (ChromaDB)
                                     │
                                     │ top-K similarity search
                                     ▼
                           Threshold check (e.g. distance < 0.25)
                                     │
                                     ▼
                     Duplicate report: per candidate ->
                     [status, best_match_id, distance, cameo_text]
```

The report drives the engineer's decision - *merge*, *reject*, or
*import as new*.

## Inputs we will need

- `data/cameo_requirements.csv` (or similar): the existing Cameo
  requirements, one per row. Minimum columns: `req_id`, `text`.
  For the practice we can hand-roll ~10-15 rows that mimic a real
  airbag/ALKS backlog.
- `data/new_candidates.xlsx`: the incoming batch. Same text column
  shape, plus any Excel-side metadata the engineer cares about
  (author, change request ID).

## Outputs

- Console summary: per candidate, the best match and its distance,
  with a `LIKELY DUPLICATE` / `PROBABLY NEW` / `UNCERTAIN` label
  driven by the distance threshold.
- Optional: `report.csv` with the same information, so the engineer
  can sort/filter in Excel.

## Stack decisions

| Decision | Choice | Reason |
| -------- | ------ | ------ |
| Framework | **LangChain** | matches `naive-rag-langchain/` for session continuity |
| Embedding model | **`nomic-embed-text`** (Ollama) | keeps dependency parity with the first practice |
| Vector store | **ChromaDB** (local, persistent) | same as naive-rag-langchain |
| **Retrieval approach** | **Hybrid - LangChain `EnsembleRetriever`** fusing `BM25Retriever` + `Chroma.as_retriever()` | engineering requirements are riddled with codes (DTC-B1620, ACU-A3, signal names). BM25 nails the literal tokens; vectors handle paraphrased prose. `EnsembleRetriever` does the RRF-style fusion for us. |
| Excel reader | `pandas` + `openpyxl` | - |
| Duplicate threshold | hardcoded, tune at kickoff | make configurable only if we need it |

### Why hybrid search is the right default here

A requirement like *"log DTC-B1620 on deployment failure"* contains
tokens an embedding model has no reason to privilege. An engineer who
pastes *"should emit DTC B1620 when deploy fails"* into Excel will
get a mediocre cosine match - but an *excellent* BM25 match on the
shared token `dtc-b1620`. The sample CSV is deliberately seeded with
such identifiers (part codes like `ACU-A3`, DTCs like `DTC-B1621`,
signal names like `SteeringTorqueRequest`, ECU IDs like `ADAS-L1`) so
the hybrid approach has something to pin down.

## Things worth thinking about before we code

1. **Threshold tuning is corpus-specific.** `0.25` is a plausible
   starting point for `nomic-embed-text` cosine distance, but we may
   want a `tune_threshold.py` helper that scans a labeled pair set
   and plots precision/recall.
2. **Bucketing by project / ASIL.** We may want to only compare an
   incoming "airbag" requirement against existing "airbag"
   requirements. Metadata filtering, same trick as
   `advanced-rag/02-mbse-requirements/`.
3. **What counts as a duplicate?** Pure semantic match? Semantic
   match + same subsystem? Semantic match within the same ASIL?
   Decide with a small labeled set *before* tuning the threshold.
4. **Report format.** Console is fine for the practice, but if this
   ever runs as a pre-import hook, think about how the output lands
   in the reviewer's hands (CSV, Excel sheet with highlighted rows,
   a GitHub-style PR comment, etc.).

## Open questions (to resolve at kickoff)

- [ ] Do we want LLM-based re-explanation *why* two reqs are
      duplicates, or is the distance score enough for the engineer?
- [ ] Do we want to persist the Cameo-side embeddings between runs
      (yes - that's what makes the pre-import check fast)?
- [ ] Do we want to detect duplicates *within* the incoming Excel
      batch too, not just against the existing model?

## When we start, the folder should look like

```
excel-to-cameo-dedup/
├── README.md               <- this file, promoted to the real README
├── requirements.txt
├── ingest_cameo.py         <- read cameo_requirements.csv, embed, upsert
├── check_candidates.py     <- read new_candidates.xlsx, search, report
├── data/
│   ├── cameo_requirements.csv
│   └── new_candidates.xlsx
└── chroma_db/
```

## How this fits the main repo's roadmap

This is still **Naive RAG** at the core - vector similarity + a
threshold. It's a practical first step toward Advanced RAG
(metadata-filtered search by project/ASIL) and eventually Agentic
RAG (an agent that reviews a whole batch and files PRs).

See the root [`README.md`](../../../README.md) for the full type
progression.
