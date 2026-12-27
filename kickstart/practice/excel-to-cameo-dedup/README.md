# Excel -> Cameo requirement duplicate check

A production-shaped Hybrid RAG pre-import check for SysML requirements.

> Before creating a new SysML requirement from Excel, search the
> existing Cameo model for semantically similar requirements and
> report possible duplicates.

The scenario: a systems engineer has an Excel sheet of candidate
requirements (new intake, change request, migration from another
tool). Each row might already exist in the Cameo model under slightly
different wording. A keyword search won't catch it. A pure embedding
search misses hard-token hits like `DTC-B1621` or `ACU-A3`. Hybrid
retrieval (BM25 + vector) catches both ends.

## What this ships

```
excel-to-cameo-dedup/
├── ingest_cameo.py          Read CSV -> embed -> upsert into ChromaDB.
├── check_candidates.py      Read Excel -> hybrid-search -> label -> report.
├── data/
│   ├── cameo_requirements.csv    12 realistic MBSE requirements.
│   └── new_candidates.xlsx       7 candidate rows that exercise all 3 labels.
├── scripts/
│   └── make_candidates_xlsx.py   Regenerate the xlsx when you edit the source list.
├── tests/
│   ├── test_ingest.py       Unit tests for the CSV loader.
│   ├── test_classify.py     Unit tests for threshold -> label.
│   └── test_end_to_end.py   Real Ollama + real Chroma integration tests.
├── requirements.txt
├── pytest.ini
└── README.md                (this file)
```

A single `report.csv` is produced each time `check_candidates.py` runs.

## Stack

| Component | Choice |
| --------- | ------ |
| Framework | **LangChain** 1.x (EnsembleRetriever in `langchain-classic`, BM25Retriever in `langchain-community`) |
| Embedding model | `nomic-embed-text` (served by local Ollama) |
| Vector store | ChromaDB (local, persistent) |
| Lexical scorer | BM25 via `rank_bm25` (wrapped by `BM25Retriever`) |
| Fusion | `EnsembleRetriever(weights=[0.5, 0.5])` - Reciprocal Rank Fusion under the hood |
| Excel reader | pandas + openpyxl |
| Output | formatted console report + `report.csv` for Excel triage |

## Why hybrid search?

Engineering requirements are *riddled with codes*: part numbers (`ACU-A3`,
`HPC-H3`, `CSA-F200`), DTCs (`DTC-B1620`, `DTC-B1621`, `DTC-P2A00`), ECU
IDs (`ADAS-L1`, `TCU-G7`), and signal names (`SteeringTorqueRequest`,
`GearState`, `VehicleSpeed`).

- **Pure vector search** treats `DTC-B1621` as an opaque string and
  ranks it no better than any other hyphenated token.
- **Pure BM25** is blind to paraphrase - *"must deploy inside 30 ms"*
  vs *"shall deploy within 30 milliseconds"* share no high-signal
  tokens.

`EnsembleRetriever` runs both and fuses their ranks, so either signal
can win on its home turf. In the sample data, `CAND-002`
(contains `DTC-B1621` verbatim) matches `REQ-SAF-0045` at distance
`0.1488` because BM25 drags it into the top pool and vector cosine
confirms it.

## Prerequisites

1. [Ollama](https://ollama.com/download) installed and running
   (`ollama serve`).
2. The embedding model pulled:
   ```bash
   ollama pull nomic-embed-text
   ```

## Install

```bash
cd kickstart/practice/excel-to-cameo-dedup
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
# 1. Build (or refresh) the Cameo index from the CSV.
python ingest_cameo.py
# -> Collection 'cameo_requirements' at ./chroma_db now holds 12 requirements.

# 2. Check the candidate requirements in data/new_candidates.xlsx.
python check_candidates.py
```

### Expected output on the sample data

```
[LIKELY DUPLICATE]  CAND-001   (distance 0.1472)   -> REQ-SAF-0012
[LIKELY DUPLICATE]  CAND-002   (distance 0.1488)   -> REQ-SAF-0045   (BM25 locks on DTC-B1621)
[UNCERTAIN       ]  CAND-003   (distance 0.4869)   -> REQ-ADAS-0101
[UNCERTAIN       ]  CAND-004   (distance 0.3058)   -> REQ-SAF-0046
[LIKELY DUPLICATE]  CAND-005   (distance 0.2791)   -> REQ-INF-0007
[PROBABLY NEW    ]  CAND-006   (distance 0.6217)   -> REQ-HMI-0021   (tachometer vs speedometer)
[LIKELY DUPLICATE]  CAND-007   (distance 0.2455)   -> REQ-PWR-0033   (BM25 locks on GearState)

Summary  |  LIKELY DUPLICATE: 4   UNCERTAIN: 2   PROBABLY NEW: 1
```

`report.csv` carries the same information in a format the reviewer
can sort and filter in Excel.

## Knobs you'll tune

All live near the top of `check_candidates.py`:

| Knob | Default | What it changes |
| ---- | ------- | --------------- |
| `TOP_K` | `3` | How many hits each retriever returns before fusion. |
| `DUPLICATE_THRESHOLD` | `0.30` | Cosine distance under this -> `LIKELY DUPLICATE`. |
| `UNCERTAIN_THRESHOLD` | `0.50` | Cosine distance between the two thresholds -> `UNCERTAIN`; above -> `PROBABLY NEW`. |
| `ENSEMBLE_WEIGHTS` | `[0.5, 0.5]` | `[BM25 weight, vector weight]`. Push BM25 higher when your corpus is code-heavy, push vector higher when it's prose-heavy. |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Swap for any Ollama embedding model. Rerun `ingest_cameo.py` after swapping (vectors live in a model-specific space). |

### Tuning thresholds

Thresholds are **corpus-specific**. The defaults were picked against
the shipped CSV using `nomic-embed-text`. To retune for your data:

1. Hand-label a few known-duplicate and known-novel pairs.
2. Score them with the current weights and look at the distance
   distribution.
3. Pick `DUPLICATE_THRESHOLD` to maximise precision on the
   known-duplicates, and `UNCERTAIN_THRESHOLD` to catch the
   borderline cases a human should see.

## Updating the sample data

The CSV is a plain file - edit it in any editor. The XLSX is a binary;
to add or change candidates, edit the `CANDIDATES` list in
`scripts/make_candidates_xlsx.py`, then run:

```bash
python scripts/make_candidates_xlsx.py
```

That rewrites `data/new_candidates.xlsx` from the Python source of truth.

## Testing

```bash
pytest
```

- **Unit tests** (`test_ingest.py`, `test_classify.py`) run without
  network and cover the CSV loader, threshold boundaries, truncation,
  and Verdict immutability.
- **Integration tests** (`test_end_to_end.py`) ingest the real CSV
  into a `tmp_path` Chroma store and call the real Ollama. They
  assert the three headline behaviours:
    1. A paraphrased REQ-SAF-0012 lands as LIKELY DUPLICATE.
    2. A novel tachometer requirement lands as PROBABLY NEW.
    3. A candidate carrying `DTC-B1621` is BM25-boosted onto
       REQ-SAF-0045.
  These auto-skip when Ollama is not reachable.

## Troubleshooting

- **`ModuleNotFoundError: langchain_classic`** - LangChain >= 1.0
  moved `EnsembleRetriever` into a separate package.
  `pip install langchain-classic`.
- **`No module named pytest`** - `pip install -r requirements.txt`
  (pytest is listed there now).
- **`The ChromaDB collection is empty`** - run `python ingest_cameo.py`
  first.
- **Everything shows `PROBABLY NEW`** - thresholds are tuned for
  `nomic-embed-text`. If you swapped to another embedding model, the
  distance distribution shifts and the thresholds need retuning.
- **Deprecation warning about `langchain-community`** - expected
  with LangChain 1.x; BM25Retriever hasn't been migrated to a
  dedicated integration package yet. The deprecation is suppressed
  in `pytest.ini` so the test output stays clean.

## How this fits the main repo

This practice is the **LangChain** incarnation of the hybrid retrieval
pattern already implemented framework-free in
[`advanced-rag/03-chunking-and-reranking/`](../../../advanced-rag/03-chunking-and-reranking/).
Same idea, different ergonomics:

| | Framework-free (module 03) | LangChain (this folder) |
| --- | --- | --- |
| BM25 | `rank_bm25` directly | `BM25Retriever.from_documents(...)` |
| Vector search | `collection.query(query_texts=...)` | `Chroma.as_retriever(search_kwargs=...)` |
| Fusion | Weighted normalized sum in `src/rerank.py` | `EnsembleRetriever(weights=[...])` (RRF under the hood) |

See the root [`README.md`](../../../README.md) for the full RAG-type
roadmap this slots into (Advanced RAG, with Agentic RAG as the next
step up).

## References

Pinned alongside the code at the top of `ingest_cameo.py` and
`check_candidates.py`; mirrored here for discoverability.

### Papers

- **Gao et al.** - *"Retrieval-Augmented Generation for Large Language Models: A Survey"* (2023/2024). The canonical map of the RAG design space.  
  <https://arxiv.org/abs/2312.10997>
- **Robertson & Zaragoza** - *"The Probabilistic Relevance Framework: BM25 and Beyond"* (Foundations and Trends in IR, 2009). Where the BM25 formula on this page comes from.  
  <https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf>
- **Cormack, Clarke, Buettcher** - *"Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods"* (SIGIR 2009). The fusion method `EnsembleRetriever` uses under the hood.  
  <https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf>
- **Nussbaum et al.** - *"Nomic Embed: Training a Reproducible Long Context Text Embedder"* (2024). The embedding model this practice uses.  
  <https://arxiv.org/abs/2402.01613>

### Books

- **Jay Alammar & Maarten Grootendorst** - *"Hands-On Large Language Models"* (O'Reilly, 2024). Chapters on dense + sparse retrieval and hybrid search.  
  <https://github.com/HandsOnLLM/Hands-On-Large-Language-Models>
- **Lewis Tunstall, Leandro von Werra, Thomas Wolf** - *"Natural Language Processing with Transformers"* (O'Reilly, 2022). Transformer + embedding fundamentals the retriever sits on top of.  
  <https://github.com/nlp-with-transformers/notebooks>

### Source repositories

- LangChain - <https://github.com/langchain-ai/langchain>
- LangChain-Chroma integration - <https://github.com/langchain-ai/langchain-chroma>
- ChromaDB - <https://github.com/chroma-core/chroma>
- Ollama - <https://github.com/ollama/ollama>
- `rank_bm25` (what `BM25Retriever` wraps) - <https://github.com/dorianbrown/rank_bm25>

### Project docs

- EnsembleRetriever how-to - <https://python.langchain.com/docs/how_to/ensemble_retriever/>
- LangChain Chroma vector store - <https://python.langchain.com/docs/integrations/vectorstores/chroma/>
- `nomic-embed-text` on Ollama - <https://ollama.com/library/nomic-embed-text>
