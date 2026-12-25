# rag-under-the-hood

Hands-on, framework-free modules that build a Retrieval-Augmented Generation
system from the ground up.

## Modules

| # | Module | What you learn |
| - | ------ | -------------- |
| 01 | [`01-chromadb-foundations/`](01-chromadb-foundations/) | Embeddings, ChromaDB, semantic search |

## What is RAG?

**RAG** stands for **Retrieval-Augmented Generation**.

At its core, RAG is a simple three-step pattern:

1. **Retrieve** information — fetch relevant context from an external knowledge source (documents, a vector database, an API, etc.).
2. **Add** it to the LLM's context — inject the retrieved information into the prompt alongside the user's question.
3. **Generate** an answer — let the LLM produce a response grounded in that retrieved context.

In short: **Retrieve → Add → Generate**.

This pattern lets an LLM answer questions using knowledge it wasn't trained on, stay up to date with changing information, and ground its responses in verifiable sources.

## The three components of a RAG system

A full RAG system has three distinct pieces. Each does one job and only one job — a lot of early confusion comes from blurring "the model that embeds" with "the model that answers."

| Component          | Job                                     | Example                  |
| ------------------ | --------------------------------------- | ------------------------ |
| **Embedding Model**| Generates vectors from text             | `all-MiniLM-L6-v2`       |
| **Vector Database**| Stores and searches vectors             | ChromaDB                 |
| **Chat Model**     | Generates human-readable responses      | Claude, GPT, Llama, etc. |

## Vector Databases

A **vector database** is a database purpose-built to store and query high-dimensional vectors (embeddings). Instead of exact-match lookups like a traditional database, it finds entries that are *semantically similar* to a query vector.

### Why vector databases matter

They provide an efficient representation of complex data by focusing on:

- **Dimensionality** — compressing rich content (text, images, audio) into fixed-length vectors.
- **Uniformity** — every item lives in the same embedding space, making them directly comparable.
- **Leveraging ML models** — embeddings are produced by trained models that capture meaning, not just keywords.
- **Similarity search** — nearest-neighbor queries surface conceptually related items.
- **Performance & scalability** — specialized indexes (HNSW, IVF, etc.) keep search fast over millions of vectors.
- **Improved user experience** — results feel relevant, not just literal.
- **Real-time retrieval** — low-latency lookups suitable for interactive apps.

### How vectors represent data

```
Text / Image / Audio  ──►  Embedding Model  ──►  [0.12, -0.34, 0.88, ...]  (vector)
                                                         │
                                                         ▼
                                              Stored in Vector DB

Query  ──►  Embedding Model  ──►  Query Vector  ──►  Nearest-Neighbor Search  ──►  Results
```

The same embedding model must be used for both indexing and querying so the vectors live in a comparable space.

### RAG pipeline with a vector database

**Indexing pipeline:**

```
Documents  ──►  Chunks  ──►  Embeddings  ──►  Vector DB
```

**Query pipeline:**

```
Question  ──►  Embed  ──►  Search  ──►  Retrieve  ──►  LLM  ──►  Answer
```

A few practical rules of thumb:

- Use the **same embedding model** across indexing and querying.
- Favor embedding **quality over quantity** — a smaller set of well-chunked, high-quality embeddings usually beats a larger noisy set.
- **Test retrieval separately** from generation — if the retriever returns the wrong chunks, no amount of prompt engineering will save the final answer.

### Common use cases

- Recommendation systems
- Image retrieval and similarity search
- Natural Language Processing (NLP)
- Fraud detection
- Bioinformatics
- RAG over internal documents / knowledge bases

### Transformer architecture (quick note)

Modern embedding models are built on the **Transformer** architecture:

- **Encoder** — turns input tokens into contextual representations.
- **Self-attention** — lets each token attend to every other token to capture context.
- **Decoder** — generates output tokens (used in generative LLMs; pure embedding models often use encoder-only variants).

### Example: Chroma workflow

[Chroma](https://www.trychroma.com/) is a popular open-source vector database often used in RAG prototypes.

```
            ┌──────────────┐
Documents ─►│  Embedding   │─► Embeddings ─► ┌──────────┐
            │ (e.g. OpenAI)│                 │  Chroma  │
            └──────────────┘                 └────┬─────┘
                                                  │
User Query ─► Embedding ─► Similarity Search ─────┘
                              │
                              ▼
                        Retrieved Context
                              │
                              ▼
                        LLM (with context) ─► Answer
```
