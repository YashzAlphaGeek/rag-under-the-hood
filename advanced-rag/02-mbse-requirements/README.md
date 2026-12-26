# 02 - MBSE Requirements RAG

Phase 2 of `rag-under-the-hood`: the foundations from Module 01 applied to the
actual target use case - **semantic retrieval over MBSE and requirements
artifacts**.

See the [repo-level Purpose and Problem statement](../README.md#purpose) for
the why. This module is the concrete first step toward it.

## What this module does

Given a small, hand-written corpus that mimics the kind of text engineering
teams actually sit on top of:

- IBM DOORS / CodeBeamer style **requirements** (`REQ-SAF-0012`,
  `REQ-ADAS-0101`, ...)
- Cameo / SysML **model blocks** (`SYSML-AIRBAG-ACU`, `SYSML-LANE-CTRL`)
- AUTOSAR **software components** (`ARXML-SWC-AIRBAG-DRV`, ...)
- ASPICE / ISO 26262 **standard clauses** (`ASPICE-SYS.3`,
  `ISO26262-4-7.4.2`)

...an engineer can ask natural-language questions like:

- *"Within how many milliseconds must the driver airbag deploy?"*
- *"Which component maintains lane centering at highway speeds?"*
- *"Which standard says technical safety requirements must trace to
  architecture?"*

...and get the top-K most relevant artifacts back, each with a citation
suitable for a review document:

```
[REQ-SAF-0012 - requirement - DOORS / Airbag - ASIL D]
   distance   : 0.42
   similarity : 0.58
   The driver airbag shall deploy within 30 milliseconds of a frontal crash
   signal exceeding 20 g longitudinal acceleration...
```

## What's new vs. Module 01

| Capability             | Module 01 | Module 02 |
| ---------------------- | --------- | --------- |
| Text -> embedding      | ✓         | ✓         |
| Vector storage         | ✓         | ✓         |
| Semantic retrieval     | ✓         | ✓         |
| Domain-realistic corpus| -         | ✓         |
| Stable artifact IDs    | basic     | ✓ (used as citation key) |
| Metadata (type / project / ASIL) | -  | ✓         |
| Metadata filtering     | -         | ✓ (type, project, combined) |
| Citation-formatted output | -      | ✓         |

## Sample corpus

11 synthetic artifacts across 5 projects and 4 artifact types. No real
customer content - every line is hand-written to resemble a plausible
DOORS requirement, Cameo block description, ARXML component, or ASPICE
clause.

| Type           | Count | Example IDs |
| -------------- | ----- | ----------- |
| `requirement`  | 5     | `REQ-SAF-0012`, `REQ-ADAS-0101`, `REQ-PWR-0033`, ... |
| `sysml-block`  | 2     | `SYSML-AIRBAG-ACU`, `SYSML-LANE-CTRL` |
| `arxml-swc`    | 2     | `ARXML-SWC-AIRBAG-DRV`, `ARXML-SWC-LANE-MGR` |
| `standard`     | 2     | `ASPICE-SYS.3`, `ISO26262-4-7.4.2` |

Each artifact carries `artifact_id`, `artifact_type`, `source`, `project`,
and (for requirements + model/SW components) an `asil` level. Those
metadata fields are what the filter options in the CLI query against.

## Installation

```bash
cd 02-mbse-requirements

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

First ingest or question will trigger a one-time ~80 MB download of the
`all-MiniLM-L6-v2` ONNX model.

## Running

From inside `02-mbse-requirements/`:

```bash
python -m src.main
```

Menu:

```
 1. Ingest sample MBSE corpus
 2. List stored artifacts
 3. Ask an engineering question
 4. Ask, filtered by artifact type
 5. Ask, filtered by project
 6. Show collection statistics
 7. Exit
```

Recommended first-run order: `1 -> 2 -> 3 -> 4 -> 5`.

## Metadata filtering

Option 4 restricts retrieval to one artifact type. Useful patterns:

- `requirement` only -> use during a formal review to only surface
  requirements, not commentary from ASPICE.
- `standard` only -> *"which clause backs up this review comment?"*
- `sysml-block` only -> *"which block in the architecture is responsible
  for lane keeping?"*

Option 5 restricts by project (`airbag`, `alks`, `powertrain`,
`infotainment`, `cross-cutting`). Useful in multi-project deployments
where the engineer should only see their own project's artifacts.

## Citation format

Each hit renders as:

```
[<artifact_id> - <artifact_type> - <source> - ASIL <level>]
```

For standards (where ASIL does not apply) the trailing `ASIL` segment is
omitted. These citations are stable: they come from the artifact's
`artifact_id` field, not from the embedding or distance, so they can be
copied straight into a traceability matrix or review minutes.

## Example session

```
Choose an option [1-7]: 1
Ingesting MBSE sample corpus (upsert - no duplicates)...
Done. Collection now holds 11 artifacts.

Choose an option [1-7]: 3
Enter your engineering question: within how many milliseconds must the driver airbag deploy?

Top 3 matches for: "within how many milliseconds must the driver airbag deploy?"

1. [REQ-SAF-0012 - requirement - DOORS / Airbag - ASIL D]
   distance   : 0.42
   similarity : 0.58
   The driver airbag shall deploy within 30 milliseconds of a frontal crash
   signal exceeding 20 g longitudinal acceleration...

2. [ARXML-SWC-AIRBAG-DRV - arxml-swc - ARXML / Airbag - ASIL D]
   ...

3. [SYSML-AIRBAG-ACU - sysml-block - Cameo / Airbag Architecture - ASIL D]
   ...
```

## Running tests

```bash
pytest
```

Tests cover ingestion, idempotency, metadata capture, retrieval of known
artifacts for realistic questions, metadata filtering (type, project,
combined), citation formatting (with and without ASIL), and persistence
across client reinit. Every test uses `tmp_path`, so your real
`chroma_data/` is never touched.

## What's next

This is Phase 2 in the repo's scope table. Still to come:

- **Phase 3** - metadata filtering by richer attributes (ASIL level,
  change status) and reranking.
- **Phase 4** - a grounded answer generator that cites the specific
  `artifact_id` it used for each statement.
- **Phase 5** - retrieval-backed agent for Cameo model cleanup.

---

> **Scope reminder:** The corpus is small and synthetic on purpose. Scaling
> to real DOORS / Cameo exports is a chunking and export-format problem,
> not a retrieval problem - that work belongs to Phase 3 and later.
