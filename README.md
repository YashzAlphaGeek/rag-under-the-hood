# rag-under-the-hood

Hands-on, framework-free modules that build a Retrieval-Augmented Generation
system from the ground up - with a specific target use case in mind.

## Purpose

Engineering teams in automotive, medical, and PLM programs sit on top of
enormous amounts of structured text: **IBM DOORS requirements**, **Cameo /
SysML model documentation**, **ARXML descriptors**, **ASPICE** and **ISO
26262** artifacts, change tickets in CodeBeamer, architectural decision
records, review minutes. Most of this content is still searched with
keyword `grep`, so the people who actually need to find *"the three
requirements most relevant to this airbag ECU change"* either know the
exact wording the author used, or they ask a colleague.

This repo builds a Retrieval-Augmented Generation (RAG) system **from
scratch** (no LangChain, no LlamaIndex, no cloud) targeting exactly that
problem.

## Problem statement

> Given a corpus of engineering artifacts - requirements (DOORS /
> CodeBeamer), SysML / Cameo model text, ARXML descriptors, ASPICE &
> safety documentation - and an engineer's natural-language question
> such as *"what are the airbag-deployment requirements that apply to
> ECU-07?"*, return the top-K most semantically relevant artifacts and,
> eventually, a grounded natural-language answer with citations back
> to the source artifact and its ID.

### Why this matters in practice

- **Requirement-to-component linking** (cf. the ALM-PLM continuity work
  between CodeBeamer and 3DEXPERIENCE) fails when the engineer can't
  find the right requirement to link to. Semantic retrieval closes
  that gap.
- **Cross-tool traceability** (cf. DOORS Next ↔ Rhapsody) depends on
  matching requirement intent to architectural element - a vector
  similarity problem, not a string-match problem.
- **Governed multi-agent MBSE tooling** - the kind that cleans and
  migrates large Cameo models - needs a retrieval layer underneath it.
  This repo *is* that retrieval layer.

## Scope

Folders are grouped by the **RAG type** each module demonstrates. The
grouping itself is a worked example of **Modular RAG** - every layer is
a standalone, swappable component.

```
rag-under-the-hood/
├── naive-rag/        <- the textbook primitive
│   └── 01-chromadb-foundations/
├── advanced-rag/     <- retrieval + generation optimizations
│   ├── 02-mbse-requirements/
│   ├── 03-chunking-and-reranking/
│   └── 04-grounded-answers/
└── agentic-rag/      <- LLM-driven multi-step reasoning
    └── 05-governed-agent/
```

| Phase | Module | Goal |
| ----- | ------ | ---- |
| 1 | [`naive-rag/01-chromadb-foundations/`](naive-rag/01-chromadb-foundations/) | Text → embeddings → ChromaDB → semantic retrieval. The primitive. |
| 2 | [`advanced-rag/02-mbse-requirements/`](advanced-rag/02-mbse-requirements/) | Same primitive applied to DOORS / SysML / ARXML / ASPICE artifacts, with metadata filtering and citation-ready output. |
| 3 | [`advanced-rag/03-chunking-and-reranking/`](advanced-rag/03-chunking-and-reranking/) | ReqIF-aware chunking + hybrid reranking (vector similarity fused with BM25 via weighted normalized scores). |
| 4 | [`advanced-rag/04-grounded-answers/`](advanced-rag/04-grounded-answers/) | Local LLM (Ollama) generates answers with `[ARTIFACT-ID]` citations; a validator catches hallucinated citations. |
| 5 | [`agentic-rag/05-governed-agent/`](agentic-rag/05-governed-agent/) | Governed agent loop: tool catalog, bounded step budget, duplicate-call detection, structured trace, fail-closed refusal. |

Phase 1 is the plumbing on a generic corpus. Phase 2 is that same
plumbing pointed at a realistic engineering corpus so the retrieval
behavior is meaningful end-to-end. Later phases layer chunking,
reranking, grounded answers, and agent control on top.

## Modules

| # | Module | RAG type | What you learn |
| - | ------ | -------- | -------------- |
| 01 | [`naive-rag/01-chromadb-foundations/`](naive-rag/01-chromadb-foundations/) | Naive | Embeddings, ChromaDB, semantic search |
| 02 | [`advanced-rag/02-mbse-requirements/`](advanced-rag/02-mbse-requirements/) | Advanced | Semantic retrieval over DOORS / SysML / ARXML / ASPICE artifacts with metadata filters and citations |
| 03 | [`advanced-rag/03-chunking-and-reranking/`](advanced-rag/03-chunking-and-reranking/) | Advanced | ReqIF chunker, paragraph chunker, hybrid vector+BM25 reranking |
| 04 | [`advanced-rag/04-grounded-answers/`](advanced-rag/04-grounded-answers/) | Advanced | Augmented prompting, local Ollama LLM, cited answers, citation validation |
| 05 | [`agentic-rag/05-governed-agent/`](agentic-rag/05-governed-agent/) | Agentic | Tool-using agent, bounded step budget, structured trace, fail-closed refusal |

## What is RAG?

**RAG** stands for **Retrieval-Augmented Generation**.

At its core, RAG is a simple three-step pattern:

1. **Retrieve** information - fetch relevant context from an external knowledge source (documents, a vector database, an API, etc.).
2. **Add** it to the LLM's context - inject the retrieved information into the prompt alongside the user's question.
3. **Generate** an answer - let the LLM produce a response grounded in that retrieved context.

In short: **Retrieve → Add → Generate**.

This pattern lets an LLM answer questions using knowledge it wasn't trained on, stay up to date with changing information, and ground its responses in verifiable sources.

## Types of RAG

The literature (and marketing) uses many names for RAG variants. In practice almost all of them are combinations of four patterns, ordered here from the simplest to the most capable.

| Type | What it adds | Where it lives in this repo |
| ---- | ------------ | --------------------------- |
| **Naive (Vanilla) RAG** | The textbook three-step loop: embed → store → retrieve top-K → stuff into prompt → generate. One retrieval, one LLM call, no filtering. | [`naive-rag/`](naive-rag/) - module 01, the primitive. |
| **Advanced RAG** | Adds pre-retrieval (query rewriting, HyDE, multi-query), smarter retrieval (hybrid dense+sparse, domain-aware chunking), post-retrieval (reranking, metadata filtering, context compression), and grounded generation (strict system prompts, citation validation). | [`advanced-rag/`](advanced-rag/) - modules 02 (metadata filters), 03 (ReqIF chunker + hybrid vector/BM25 rerank), and 04 (augmented prompt + citation validator). |
| **Modular RAG** | Treats every stage as a swappable component in a pipeline, so you can plug in a different retriever, reranker, generator, or validator without rewriting the system. The modularity *is* the architecture. | The `naive-rag / advanced-rag / agentic-rag` folder split *is* a modular RAG. Each module behind that split is a standalone layer behind a shared contract. |
| **Agentic RAG** | An LLM-driven agent decides *when* to retrieve, *which* filters to apply, and *when to stop*. Supports multi-step reasoning over the corpus (*"find all airbag requirements → check which are covered by this SysML block → report the gaps"*) and lets the retriever be one tool among several. | [`agentic-rag/`](agentic-rag/) - module 05, the governed agent on top of 01-04. |

A few other variants you will see in the wild - **not** in this repo, called out for orientation:

- **Hybrid RAG** - combines dense (vector) and sparse (BM25 / TF-IDF) retrieval. Module 03 does this at the reranking stage.
- **GraphRAG** - retrieval over a knowledge graph instead of (or alongside) a vector index. Microsoft's naming; useful when relationships matter more than raw similarity.
- **Self-RAG / Corrective RAG (CRAG)** - the model critiques its own retrieval and generation, retries, or falls back to web search when confidence is low.
- **Multi-modal RAG** - the corpus and queries include images, audio, or video, not just text.

### How to pick a flavour

| If your situation is... | Start with... |
| ----------------------- | ------------- |
| "Can I even do RAG on this content?" | Naive RAG - validate the premise with the cheapest possible setup. |
| Retrieval returns technically-relevant but unhelpful chunks | Advanced RAG - add chunking, filtering, and/or reranking. |
| You want to swap LLMs or vector DBs without rewriting the system | Modular RAG - introduce clean contracts between stages. |
| A single retrieval can't answer the question; you need to plan multiple lookups | Agentic RAG - give the LLM tools and a loop. |

## The three components of a RAG system

A full RAG system has three distinct pieces. Each does one job and only one job - a lot of early confusion comes from blurring "the model that embeds" with "the model that answers."

| Component          | Job                                     | Example                  |
| ------------------ | --------------------------------------- | ------------------------ |
| **Embedding Model**| Generates vectors from text             | `all-MiniLM-L6-v2`       |
| **Vector Database**| Stores and searches vectors             | ChromaDB                 |
| **Chat Model**     | Generates human-readable responses      | Claude, GPT, Llama, etc. |

## How these components fit together (end-to-end)

A RAG system is a pipeline of small, well-defined stages. The important thing is to see what *moves* between stages - text, vectors, or a prompt - because confusing those is the fastest way to misunderstand RAG.

### Indexing phase (one-time, per document)

1. **Ingestion & chunking.** Source documents are ingested, parsed, and optionally divided into smaller segments called **document chunks**. Chunking matters because embedding models have a fixed input window and because smaller, focused chunks tend to retrieve more cleanly.
2. **Embedding.** Each document (or chunk) is transformed into a numerical vector called an **embedding** using a trained **embedding model** - either from an external provider such as OpenAI, or through ChromaDB's built-in **embedding function**, which uses the local `all-MiniLM-L6-v2` model by default. These embeddings represent the semantic characteristics of the source text as points inside a high-dimensional **embedding space** (also called a vector space).
3. **Storage.** The embeddings are stored and indexed in a **vector database** (vector store) such as ChromaDB, along with the corresponding original text, unique identifiers, and optional metadata.

### Query phase (per user question)

4. **Query embedding.** When a user submits a natural-language query, the **same** embedding model (or a compatible query encoder) converts the question into a **query embedding** that lives in the same embedding space as the stored document vectors - which is what makes meaningful comparison possible.
5. **Similarity search.** ChromaDB performs **vector similarity search**, typically a nearest-neighbor algorithm with a configured distance metric such as **cosine distance** or **Euclidean distance**, to identify and rank the most semantically similar document embeddings.
6. **Top-K retrieval.** Based on the configured **Top-K** parameter, the system returns the K highest-ranked documents or chunks. A higher similarity ranking indicates *semantic proximity*, **not** factual correctness - so additional techniques such as **metadata filtering**, **reranking**, and **source validation** are often layered on top to improve relevance and reliability.
7. **Augmented prompt.** The **original textual content** of the selected documents (not their numerical vectors) is combined with the user's original question and any system instructions to construct an **augmented prompt**.
8. **Generation.** The augmented prompt is passed to a **chat model (Large Language Model, or LLM)** such as an OpenAI GPT model. The LLM interprets the retrieved context, identifies relevant information, and produces a natural-language response. The LLM may synthesize information across multiple retrieved documents rather than picking just the top one, but it cannot automatically guarantee factual correctness if the sources are incomplete or contradictory.

### Who owns what

| Component            | Responsibility                                                        |
| -------------------- | --------------------------------------------------------------------- |
| **Embedding model**  | Generates vector representations of text                              |
| **Embedding function** | Provides the interface between the model and ChromaDB               |
| **Embedding space**  | Defines the mathematical representation shared by all those vectors   |
| **ChromaDB**         | Stores, indexes, and retrieves the vectors                            |
| **Retrieval pipeline** | Selects (and optionally filters / reranks) relevant source content  |
| **Chat model (LLM)** | Generates the final, context-grounded answer                          |

```mermaid
flowchart TB
    %% ============== INDEXING ==============
    subgraph IDX["Indexing pipeline (one-time, per document)"]
        direction LR
        D[Source Documents]:::io --> P[Parse]:::op
        P --> CH[Document Chunks]:::data
        CH --> EF1[Embedding Function]:::glue
        EF1 --> EM1[Embedding Model<br/>all-MiniLM-L6-v2]:::model
        EM1 --> V1[Document Vectors<br/>in embedding space]:::data
    end

    V1 --> DB[(ChromaDB<br/>vectors + text + IDs + metadata)]:::store

    %% ============== QUERY ==============
    subgraph QRY["Query pipeline (per user question)"]
        direction LR
        Q[User Query]:::io --> EF2[Embedding Function]:::glue
        EF2 --> EM2[Embedding Model<br/>same model]:::model
        EM2 --> V2[Query Vector]:::data
    end

    V2 --> SIM{{Similarity Search<br/>cosine / euclidean}}:::op
    DB --> SIM
    SIM --> TOPK[Top-K Retrieved Chunks<br/>original text, not vectors]:::data
    TOPK --> FILT[Optional: metadata filter<br/>rerank + source validation]:::op
    FILT --> AUG[Augmented Prompt<br/>question + context + instructions]:::data
    Q -. original question .-> AUG
    AUG --> LLM[Chat Model / LLM<br/>GPT / Claude / Llama]:::model
    LLM --> ANS[Context-grounded Answer]:::io

    %% ============== STYLES ==============
    classDef model fill:#DAE8FC,stroke:#6C8EBF,color:#000
    classDef store fill:#FFF2CC,stroke:#D6B656,color:#000
    classDef glue  fill:#F8CECC,stroke:#B85450,color:#000
    classDef data  fill:#E1D5E7,stroke:#9673A6,color:#000
    classDef io    fill:#D5E8D4,stroke:#82B366,color:#000
    classDef op    fill:#FFE6CC,stroke:#D79B00,color:#000
```

<sub>Blue = models (embedding & chat) &nbsp;•&nbsp; Yellow = vector database &nbsp;•&nbsp; Red = embedding function (glue) &nbsp;•&nbsp; Purple = intermediate data (chunks, vectors, prompt) &nbsp;•&nbsp; Orange = operations (parse, search, filter) &nbsp;•&nbsp; Green = user-facing input/output.</sub>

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

### Similarity metrics - how "nearest" is defined

When a vector database searches for the "nearest" vector to a query, "nearest" is not self-evident. The collection has to be configured with a specific **distance metric**, and the right metric depends on what the vectors are supposed to capture.

| Metric | What it measures | Range | Best for |
| ------ | ---------------- | ----- | -------- |
| **Cosine similarity** | Direction only (angle between vectors) | $[-1, 1]$ | Text search / RAG |
| **Dot product** | Direction **and** magnitude | $(-\infty, \infty)$ | Normalized embeddings, recommender systems |
| **Euclidean (L2)** | Positional distance in space | $[0, \infty)$ | Image retrieval, clustering |

#### Cosine similarity (text default)

Angle only, length ignored. Perfect for text embeddings, where meaning is encoded in direction, not magnitude.

$$
\cos(\theta) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \; \|\vec{B}\|}
$$

Reading the three interesting cases:

- $\cos(\theta) \approx 1$ - vectors point the same way - **similar**
- $\cos(\theta) = 0$ - vectors are perpendicular - **unrelated**
- $\cos(\theta) = -1$ - vectors point opposite ways - **opposite**

ChromaDB returns the **cosine distance**, which is simply $1 - \cos(\theta)$, so **lower = closer in meaning**. That's why every module in this repo prints `distance` as a "lower is better" number.

#### Dot product

Captures both direction and magnitude:

$$
\vec{A} \cdot \vec{B} = \|\vec{A}\| \; \|\vec{B}\| \; \cos(\theta)
$$

For *unit-length* embeddings ($\|\vec{A}\| = \|\vec{B}\| = 1$) dot product and cosine similarity are equivalent. Modern text encoders like `all-MiniLM-L6-v2` produce effectively unit-normalized outputs, which is why cosine and dot product usually rank identically in RAG - we pick cosine as the safe default.

#### Euclidean (L2) distance

Straight-line distance between two points in the embedding space:

$$
d(\vec{A}, \vec{B}) = \sqrt{\sum_{i=1}^{n} (A_i - B_i)^2}
$$

Appropriate when *where* a vector sits matters (image embeddings, clustering). Less ideal for semantic text search, where two sentences can mean the same thing but land at very different distances from the origin.

#### Angle intuition

```
cos(0°) =  1       cos(90°) = 0            cos(180°) = -1
                                                             
     A ─────► B       A                      A ◄───── B      
                      │                                      
 (same direction)     │                   (opposite)         
                      ▼                                      
                      B                                      
                (perpendicular)                              
```

#### What this repo configures

Every collection in modules 01, 02, and 03 is created with:

```python
collection = client.get_or_create_collection(
    name=...,
    embedding_function=...,
    metadata={"hnsw:space": "cosine"},
)
```

so `distance` in every CLI output is cosine distance, and `similarity` is $1 - \text{distance}$.

### Lexical retrieval: BM25

Vector similarity is semantic, which makes it great at paraphrases and terrible at exact-token match. A query like *"DTC-B1620"*, *"REQ-SAF-0012"*, or *"ACU-A3"* is just an opaque string to an embedding model - it has no reason to prefer the exact token over something semantically close. But engineering text is **riddled with codes** (part numbers, DTCs, signal names, requirement IDs, ARXML component short-names) where the exact token *is* the answer.

**BM25** (Best Matching 25) is the classical lexical scorer that fills that gap. It is a bag-of-words extension of TF-IDF:

- **Term frequency saturates** - seeing a term 10 times isn't 10x better than seeing it twice.
- **Length normalization** - long documents don't get a free boost from containing more tokens.
- **Inverse document frequency** - rare terms count more than common ones.

$$
\text{BM25}(q, d) = \sum_{t \in q} \; \text{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}
$$

Zero machine learning. Pure counting. Fast, interpretable, and brutally effective on exact-ID queries - exactly what embeddings struggle with.

### Hybrid retrieval: BM25 + vector

Pure vector: strong at semantics, blind to IDs.  
Pure BM25: strong at IDs, blind to paraphrase.

**Hybrid retrieval** runs both rankers and fuses their results. Two standard recipes:

- **Reciprocal Rank Fusion (RRF)** - sum $\frac{1}{k + \text{rank}_i}$ across rankers. Scale-free; ignores score magnitudes entirely.
- **Weighted normalized sum** - normalize each ranker's scores to $[0, 1]$, then weighted-sum. Tunable, explicit about which signal wins.

Where this shows up in the repo:

| Where | How |
| ----- | --- |
| [`advanced-rag/03-chunking-and-reranking/`](advanced-rag/03-chunking-and-reranking/) | Framework-free: `src/rerank.py` fuses `rank_bm25` scores with the cosine similarities from ChromaDB via a weighted normalized sum. |
| [`kickstart/practice/excel-to-cameo-dedup/`](kickstart/practice/excel-to-cameo-dedup/) | LangChain idiom: `EnsembleRetriever(retrievers=[BM25Retriever, vector_retriever], weights=[0.5, 0.5])` wraps the same fusion behind one object. |

**When to reach for hybrid retrieval:**

- Your corpus contains codes, IDs, acronyms, or jargon the embedding model wasn't trained on (DOORS requirement IDs, DTCs, part numbers, ARXML component names).
- Users sometimes query by exact term (*"REQ-SAF-0012"*) and sometimes by description (*"airbag deployment timing"*).
- Pure vector search returns semantically-close but obviously-wrong top hits for identifier-heavy queries.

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
