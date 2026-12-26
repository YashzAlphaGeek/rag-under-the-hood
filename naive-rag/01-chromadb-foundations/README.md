# 01 - ChromaDB Foundations

Phase 1 of a hands-on journey into Retrieval-Augmented Generation (RAG). This
module intentionally stops short of calling any LLM. The goal is to understand
the two building blocks that sit *under* a RAG system:

1. An **embedding model** that turns text into numerical vectors.
2. A **vector database** (ChromaDB) that stores those vectors and finds the
   nearest neighbors of a query vector.

---

## 1. Overview

You get a small, framework-free Python app that lets you:

- Store 5 sample documents in a persistent ChromaDB collection.
- Generate an embedding for any text you type, and see its dimensions.
- Inspect the raw vector that was stored for a given document.
- Run a semantic search: ask a question in natural language, and watch the
  database return the most relevant documents - even when they share zero
  keywords with the query.

No LangChain, no LlamaIndex, no cloud APIs, no Docker. Just Python, ChromaDB,
and the `all-MiniLM-L6-v2` embedding model running locally.

## 2. Learning objectives

By the end of this module you should be able to answer, in your own words:

- How does raw text become an embedding?
- Which component is responsible for generating embeddings?
- How are embeddings stored, and how is the original text kept alongside them?
- How does a user's question become a query vector?
- How does vector similarity search actually work?
- What does "distance" mean, and how is it different from a similarity score?
- Why can the database find a relevant document even when the query uses
  completely different words?
- Where does ChromaDB persist data on disk?

## 3. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                       INDEXING FLOW                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Raw Text  ──►  Embedding Model  ──►  Vector  ──►  ChromaDB│
│  (document)      (all-MiniLM-L6-v2)   (384 dims)   (on disk)│
│                                                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      RETRIEVAL FLOW                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   User Question  ──►  Same Embedding Model  ──►  Query Vec  │
│                                                       │     │
│                                                       ▼     │
│                                            ChromaDB similarity
│                                            search (cosine)  │
│                                                       │     │
│                                                       ▼     │
│                                            Top-k document(s)│
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

Two rules you should internalize:

- **Same model on both sides.** Query and documents must be embedded by the
  identical model. Different models produce vectors in different spaces, and
  comparing them is meaningless.
- **The embedding model and the vector database are two different things.**
  The model turns text into a vector; the database stores vectors and runs
  nearest-neighbor search on them. They just happen to be bundled by
  ChromaDB's default setup for convenience.

## 4. Technology stack

| Layer              | Choice                    |
| ------------------ | ------------------------- |
| Language           | Python 3.11+              |
| Vector DB          | ChromaDB (PersistentClient)|
| Embedding model    | `all-MiniLM-L6-v2` (local)|
| Similarity metric  | cosine                    |
| Tests              | pytest                    |

## 5. Installation

From the repo root:

```bash
cd 01-chromadb-foundations

# 1) Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt
```

The first ingestion or embedding call will download the `all-MiniLM-L6-v2`
model (~90 MB) and cache it under your user profile. That only happens once.

## 6. Running the application

From inside `01-chromadb-foundations/`:

```bash
python -m src.main
```

You will see:

```
========================================================
 ChromaDB Foundations - Interactive CLI
========================================================
 1. Ingest sample documents
 2. View stored documents
 3. Generate an embedding (custom text)
 4. Inspect a stored embedding
 5. Search documents (semantic search)
 6. Show collection statistics
 7. Exit
```

Recommended first-run order: `1 → 6 → 3 → 4 → 5`.

## 7. Generating embeddings

Pick option **3** and type any sentence:

```
Enter text to embed: Spring is a Java framework for building microservices.

Text           : Spring is a Java framework for building microservices.
Dimensions     : 384
First 10 values: [-0.021, 0.064, 0.013, 0.108, -0.045, ...]
```

Things to notice:

- The vector is **384-dimensional**. That is a property of the *model*, not
  of your sentence. Every sentence you embed with `all-MiniLM-L6-v2` will
  produce exactly 384 numbers.
- The dimensions do **not** correspond to individual words. The vector is a
  dense, learned representation of the sentence's *meaning*. There is no
  "word 7" or "programming-language" axis you can point to.

## 8. Storing documents

Option **1** stores the five built-in sample documents (Java, Python/ML,
ChromaDB, embeddings, Spring Boot). Internally:

1. The embedding function runs on each document.
2. ChromaDB stores the vector, the original text, and an ID, all in the same
   row.
3. Re-running option 1 is safe - `upsert` with stable IDs means no duplicates.

Option **2** lists them back. Option **4** prints the raw embedding that was
stored for a particular document ID.

## 9. Retrieving documents

Option **5** is the whole point of this module. Example:

```
Enter a natural-language question: which open source tool stores AI vectors?

Top 3 matches (lower distance = closer in meaning):

1. id=doc_chromadb
   distance   : 0.2140
   similarity : 0.7860  (1 - distance, cosine space)
   ChromaDB is an open-source vector database built for AI applications...

2. id=doc_embeddings
   distance   : 0.6201
   similarity : 0.3799  ...
   A text embedding is a fixed-length numerical vector...

3. id=doc_java
   distance   : 0.8832
   similarity : 0.1168  ...
```

The query shares zero keywords with "ChromaDB" or "database", yet the right
document comes back first. That's semantic search: the question and the
document live close together in the 384-dimensional meaning space.

## 10. Understanding vector dimensions

- The 384-dim vector is produced by the transformer inside
  `all-MiniLM-L6-v2`. The model's architecture fixes the output size.
- Use a different model → you get a different-sized vector (OpenAI's
  `text-embedding-3-small` is 1536 dims, for instance).
- You cannot mix vectors from two different models in the same collection
  and expect meaningful search results.

## 11. Understanding similarity distances

This collection is created with `hnsw:space = cosine`, so ChromaDB returns a
**cosine distance** for each result:

```
distance = 1 - cosine_similarity(query_vec, doc_vec)
```

- **Lower distance = better match.** A distance of 0.0 would mean the two
  vectors point in the same direction.
- For beginner-friendliness, the CLI also prints `similarity = 1 - distance`
  so a bigger number means "more similar."
- Distance is **not** a probability. Treat it as a ranking signal, not a
  confidence score.

## 12. Persistence demonstration

1. Run the app, choose **1** to ingest, then **6** to confirm the count.
2. Exit with **7**. The CLI explicitly leaves `./chroma_data` intact.
3. Run the app again. Choose **6** - the count is still the same.
4. Choose **5** without re-ingesting - the search still works. The vectors
   and their text came back from disk.

Behind the scenes, `PersistentClient` reads/writes SQLite + HNSW index files
inside `./chroma_data/`. That directory is `.gitignore`d; it's local state,
not source.

## 13. Example CLI interactions

A full happy-path walkthrough:

```
$ python -m src.main
...
Choose an option [1-7]: 1
Ingesting sample documents (upsert - no duplicates)...
Done. Collection now holds 5 documents.

Choose an option [1-7]: 3
Enter text to embed: ChromaDB is cool
Text           : ChromaDB is cool
Dimensions     : 384
First 10 values: [...]

Choose an option [1-7]: 5
Enter a natural-language question: how does Python help data scientists?
Top 3 matches ...
1. id=doc_python_ml
   ...

Choose an option [1-7]: 7
Bye - your data stays on disk in ./chroma_data.
```

## 14. Running the tests

From inside `01-chromadb-foundations/`:

```bash
pytest
```

The suite uses `tmp_path` fixtures, so your real `./chroma_data` is never
touched by tests. Covered: client init, collection creation, ingestion,
embedding generation + dimensions, semantic retrieval, empty-collection
handling, duplicate prevention, and persistence across client re-init.

## 15. Troubleshooting

- **First run is slow / seems to hang.** The `all-MiniLM-L6-v2` model is
  downloading (~90 MB). Subsequent runs reuse the local cache and are fast.
- **`ModuleNotFoundError: src`** - run from the `01-chromadb-foundations/`
  directory, not from the repo root. Or use `python -m src.main`, not
  `python src/main.py`.
- **`No module named 'chromadb'`** - activate your virtualenv and
  `pip install -r requirements.txt`.
- **I want to start from scratch.** Delete the `chroma_data/` folder. Next
  run will create an empty collection.
- **Weird SSL / certificate errors during model download.** Usually a
  corporate proxy. Try from a non-restricted network, or set
  `HF_HUB_OFFLINE=1` after you have the model cached.

---

> This module is deliberately **not** a complete RAG system. LLM calls,
> prompt engineering, chunking, and reranking come in later modules. Here,
> we're building intuition for the layer underneath all of that:
> `text → embedding → vector DB → semantic retrieval`.
