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

1. **Retrieve** information - fetch relevant context from an external knowledge source (documents, a vector database, an API, etc.).
2. **Add** it to the LLM's context - inject the retrieved information into the prompt alongside the user's question.
3. **Generate** an answer - let the LLM produce a response grounded in that retrieved context.

In short: **Retrieve → Add → Generate**.

This pattern lets an LLM answer questions using knowledge it wasn't trained on, stay up to date with changing information, and ground its responses in verifiable sources.

## The three components of a RAG system

A full RAG system has three distinct pieces. Each does one job and only one job - a lot of early confusion comes from blurring "the model that embeds" with "the model that answers."

| Component          | Job                                     | Example                  |
| ------------------ | --------------------------------------- | ------------------------ |
| **Embedding Model**| Generates vectors from text             | `all-MiniLM-L6-v2`       |
| **Vector Database**| Stores and searches vectors             | ChromaDB                 |
| **Chat Model**     | Generates human-readable responses      | Claude, GPT, Llama, etc. |

## How these components fit together

In a RAG system, documents are converted into numerical vectors called **embeddings** using an **embedding model** - either through an external provider like OpenAI, or through ChromaDB's built-in **embedding function**, which uses a local model such as `all-MiniLM-L6-v2` by default. These embeddings, along with the original text and metadata, are stored in **ChromaDB** for efficient similarity search.

When a user submits a natural-language query, the **same** embedding model (or a compatible query encoder) converts the query into a vector, which ChromaDB uses to retrieve semantically relevant documents. The retrieved text and the original question are then passed to a **chat model (LLM)** - such as an OpenAI GPT model - to generate a context-aware response.

In one line:

> The **embedding model** generates vectors, the **embedding function** connects the model to ChromaDB, **ChromaDB** stores and retrieves information, and the **chat model** generates the final answer.

```mermaid
flowchart LR
    %% Indexing path
    D[Documents]:::io --> EF1[Embedding Function]:::glue
    EF1 --> EM1[Embedding Model<br/>all-MiniLM-L6-v2]:::model
    EM1 --> V1[Document Vectors]:::data
    V1 --> DB[(ChromaDB)]:::store

    %% Query path
    Q[User Query]:::io --> EF2[Embedding Function]:::glue
    EF2 --> EM2[Embedding Model<br/>same model]:::model
    EM2 --> V2[Query Vector]:::data
    V2 --> DB
    DB --> RD[Retrieved Docs]:::data
    RD --> LLM[Chat Model<br/>GPT / Claude / Llama]:::model
    Q -. original question .-> LLM
    LLM --> A[Context-aware Answer]:::io

    classDef model fill:#DAE8FC,stroke:#6C8EBF,color:#000
    classDef store fill:#FFF2CC,stroke:#D6B656,color:#000
    classDef glue  fill:#F8CECC,stroke:#B85450,color:#000
    classDef data  fill:#E1D5E7,stroke:#9673A6,color:#000
    classDef io    fill:#D5E8D4,stroke:#82B366,color:#000
```

<sub>Blue = models (do the thinking) &nbsp;•&nbsp; Yellow = vector database (stores and searches) &nbsp;•&nbsp; Red = embedding function (the glue) &nbsp;•&nbsp; Purple = intermediate data (vectors / retrieved chunks) &nbsp;•&nbsp; Green = user-facing input/output.</sub>

## Vector Databases

A **vector database** is a database purpose-built to store and query high-dimensional vectors (embeddings). Instead of exact-match lookups like a traditional database, it finds entries that are *semantically similar* to a query vector.

### Why vector databases matter

They provide an efficient representation of complex data by focusing on:

- **Dimensionality** - compressing rich content (text, images, audio) into fixed-length vectors.
- **Uniformity** - every item lives in the same embedding space, making them directly comparable.
- **Leveraging ML models** - embeddings are produced by trained models that capture meaning, not just keywords.
- **Similarity search** - nearest-neighbor queries surface conceptually related items.
- **Performance & scalability** - specialized indexes (HNSW, IVF, etc.) keep search fast over millions of vectors.
- **Improved user experience** - results feel relevant, not just literal.
- **Real-time retrieval** - low-latency lookups suitable for interactive apps.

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
- Favor embedding **quality over quantity** - a smaller set of well-chunked, high-quality embeddings usually beats a larger noisy set.
- **Test retrieval separately** from generation - if the retriever returns the wrong chunks, no amount of prompt engineering will save the final answer.

### Common use cases

- Recommendation systems
- Image retrieval and similarity search
- Natural Language Processing (NLP)
- Fraud detection
- Bioinformatics
- RAG over internal documents / knowledge bases

### Transformer architecture (quick note)

Modern embedding models are built on the **Transformer** architecture:

- **Encoder** - turns input tokens into contextual representations.
- **Self-attention** - lets each token attend to every other token to capture context.
- **Decoder** - generates output tokens (used in generative LLMs; pure embedding models often use encoder-only variants).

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
