# 03 - Chunking + Reranking

Phase 3 of `rag-under-the-hood`. Modules 01 and 02 ingested documents
one-chunk-per-document. This module introduces the two pieces that make
the retrieval layer production-ready:

1. **Domain-aware chunking** - split real engineering exports (ReqIF,
   review minutes) into semantically meaningful pieces, not arbitrary
   byte windows.
2. **Reranking** - combine semantic vector ranking with a lexical BM25
   signal using Reciprocal Rank Fusion, so queries that mention an ID
   literally or use review-specific wording still return the right hit.

## Why chunking?

A real DOORS export or ReqIF file can contain hundreds of requirements
in a single document. Embedding the whole file as one blob throws away
granularity: the best you can return is *"this file has your answer
somewhere."* A chunker breaks the file at the natural boundary - one
`SPEC-OBJECT` = one chunk - and preserves the artifact's DOORS ID as
the chunk's primary key, so retrieval hits render as copy-paste
citations:

```
[REQ-SAF-0012 - requirement - ReqIF - ASIL D]
```

## Chunker catalog

| Chunker        | Handles       | Chunk boundary                 | Kept as metadata |
| -------------- | ------------- | ------------------------------ | ---------------- |
| `ReqIFChunker` | `.reqif` XML  | each `<SPEC-OBJECT>`           | ID, ASIL, project, title |
| `TextChunker`  | `.txt`, `.md` | blank-line-separated paragraph | source filename  |

Both chunkers emit the same [`Chunk`](src/chunkers/base.py) dataclass,
so the ingestion pipeline is agnostic to which one ran.

## Why reranking?

Semantic (vector) search is great at paraphrase matching and terrible at
exact-ID matching. A query like *"REQ-SAF-0012"* is an opaque token to
an embedding model - it looks like any other acronym. BM25, a classical
bag-of-words scorer, catches it instantly.

Rather than pick one scorer, we fuse their *ranks* (not scores) via
**Reciprocal Rank Fusion (RRF)**:

```
rrf_score(doc) = 1 / (k + vector_rank)  +  1 / (k + bm25_rank)
```

with the standard `k = 60`. RRF ignores the scale mismatch between a
0-1 cosine distance and an unbounded BM25 score, which is what makes it
robust.

The CLI shows vector-only and reranked results side-by-side so you can
*see* the fusion pay off:

```
Query: "REQ-SAF-0012"

--- Vector-only top-K ---
1. [some paraphrased airbag requirement]
2. [REQ-SAF-0012 - requirement - ReqIF - ASIL D]   <-- vector rank 2
...

--- Reranked top-K (RRF = vector + BM25) ---
1. [REQ-SAF-0012 - requirement - ReqIF - ASIL D]   <-- fused rank 1
2. [some paraphrased airbag requirement]
...
```

## Installation

```bash
cd 03-chunking-and-reranking
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

New dependency vs. Modules 01-02: [`rank_bm25`](https://pypi.org/project/rank-bm25/)
- a tiny pure-Python BM25 implementation, no PyTorch or heavy ML stack.

## Running

```bash
python -m src.main
```

Menu:

```
 1. Ingest sample ReqIF export  (samples/airbag.reqif)
 2. Ingest sample review notes  (samples/airbag-review.txt)
 3. Ingest a file by path
 4. List stored chunks
 5. Ask - compare vector-only vs reranked side by side
 6. Collection stats
 7. Exit
```

Recommended first-run order: `1 -> 2 -> 4 -> 5`.

### Sample inputs

- **`samples/airbag.reqif`** - six ReqIF `SPEC-OBJECT` entries covering
  airbag (`REQ-SAF-*`), ALKS (`REQ-ADAS-*`), and powertrain
  (`REQ-PWR-*`) requirements. Uses the real OMG tag names in a trimmed
  structure; a full ReqIF file is more verbose but parses the same way.
- **`samples/airbag-review.txt`** - a short architecture-review memo
  that *talks about* the requirements, so you can see how the chunker
  and reranker handle prose vs. structured requirements in the same
  collection.

### Queries to try

- `within how many milliseconds must the driver airbag deploy?` - pure
  semantic, both rankers agree.
- `REQ-SAF-0012` - ID lookup, BM25 drags the correct hit to #1.
- `what was the 30 ms deadline simulation margin?` - review-memo prose
  wins over the requirement itself, because the review discusses margin.
- `driver takeover warning during lane keeping` - semantic match to
  `REQ-ADAS-0102`.

## Tests

```bash
pytest
```

Covers: ReqIF chunker (count + metadata + edge cases), text chunker
(paragraph split + hard cap), reranker (ID-match boost, tie behavior,
annotations), and an end-to-end test that ingests both samples into a
`tmp_path` collection and asserts the right chunk comes back for each
realistic query.

## What's next

- **Phase 4** - grounded answer generation. Hand the top-K reranked
  chunks to an LLM with explicit *"cite the artifact ID for every
  statement"* instructions.
- **Phase 5** - retrieval-backed agent for Cameo model cleanup.

---

> **Scope note:** Real ReqIF has deeper structure (DATATYPES,
> SPEC-TYPES, RELATION-GROUPS). This chunker reads the subset that
> carries the requirement text itself, which is what retrieval cares
> about. Adding full ReqIF fidelity is a format problem, not a RAG
> problem, and belongs to a later ingestion-oriented module.
