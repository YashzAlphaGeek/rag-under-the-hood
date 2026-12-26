# Naive RAG (LangChain practice)

A small, hands-on practice of the **Naive RAG** pattern using
[LangChain](https://python.langchain.com/) + [Ollama](https://ollama.com/)
+ [ChromaDB](https://www.trychroma.com/). Two scripts:
`ingest.py` indexes a folder of text documents, `rag.py` answers
questions against that index.

## What is Naive RAG?

> In Naive RAG, the retriever selects the top-K documents based on
> **vector similarity**, and the LLM receives the **original query**,
> the **retrieved context**, and **prompt instructions** to generate a
> grounded answer.

Three ingredients, nothing more:

1. **Query** - the user's question, as-is.
2. **Context** - the K most semantically similar documents from the
   vector store.
3. **Instructions** - a system prompt telling the LLM how to use (1)
   and (2).

No reranking, no multi-query, no agent loop. Just: *retrieve -> stuff
into prompt -> generate*.

## The Naive RAG loop in this folder

```
                   ┌────────────────────┐
                   │  data/*.txt        │  (source documents)
                   └──────────┬─────────┘
                              │ ingest.py
                              ▼
                   ┌────────────────────┐
                   │  Embedding model   │  nomic-embed-text (Ollama)
                   └──────────┬─────────┘
                              │
                              ▼
                   ┌────────────────────┐
                   │  ChromaDB          │  chroma_db/   collection "programming_languages"
                   └──────────┬─────────┘
                              │
   user question  ────rag.py──┤  top-K similarity search  (K = 2)
                              ▼
                   ┌────────────────────┐
                   │  Prompt builder    │  system instructions + context + question
                   └──────────┬─────────┘
                              ▼
                   ┌────────────────────┐
                   │  Chat model        │  llama3.2:3b (Ollama, temperature 0)
                   └──────────┬─────────┘
                              ▼
                         Grounded answer
```

## Key notes

- **Vector similarity, not keyword match.** The retriever compares
  *embeddings*, so a question phrased differently from the source can
  still bring back the right document.
- **Same embedding model on both sides.** `ingest.py` and `rag.py`
  both use `nomic-embed-text`. Mixing embedding models means the
  vectors live in different spaces and retrieval breaks.
- **Top-K is a dial.** `k=2` in `rag.py` means two documents go into
  the prompt. Raise it when answers look under-informed; lower it
  when the LLM starts citing irrelevant text.
- **Temperature 0 for grounded answers.** The chat model is called
  with `temperature=0` so it sticks close to the context instead of
  improvising.
- **"I don't know" is a feature.** The prompt explicitly instructs
  the model to say *"I don't know based on the provided documents."*
  when the context is insufficient. Honest refusal beats hallucinated
  confidence.
- **Context is text, not vectors.** The prompt receives the original
  `page_content` strings - vectors are only used for the similarity
  search.
- **Persistence lives on disk.** `chroma_db/` is a real folder; once
  `ingest.py` has run, you can re-run `rag.py` as many times as you
  like without re-indexing.

## Prerequisites

1. [Ollama](https://ollama.com/download) installed and running
   (`ollama serve`).
2. Two models pulled:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2:3b
   ```
3. A `data/` folder with one or more `.txt` files (one document per
   file).

## Setup

```bash
# from inside kickstart/practice/naive-rag-langchain
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

## Run

```bash
# 1. index the documents in data/ into chroma_db/
python ingest.py

# 2. ask a question
python rag.py
```

Example session:

```
Ask a question: which language is designed for the JVM?

Retrieved Documents:
Source: java.txt
Content: Java is a high-level, class-based, object-oriented language that runs on the Java Virtual Machine (JVM)...
Source: python.txt
Content: Python is a general-purpose interpreted language...

Generated Answer:
Java, according to the provided documents, runs on the JVM.

Similarity Search Results:
Source: java.txt
Distance: 0.3421

Source: python.txt
Distance: 0.6102
```

## When Naive RAG runs out

Naive RAG works great when:
- Each document already answers a question on its own.
- The user's wording is close to the source wording, or close in
  meaning.

It starts to fall over when:
- Documents are large and the answer is a single sentence buried
  inside - you need **chunking**.
- The query mentions a specific ID or term the embedding model has
  never seen - you need **hybrid search** (vector + BM25).
- The question needs evidence from *multiple* documents the retriever
  doesn't co-rank - you need **reranking** or an **agent loop**.

Those are the next steps in the main repo's roadmap - see
[`../../../../README.md`](../../../../README.md) for the full modular
RAG progression (Advanced RAG and Agentic RAG).

## How this practice differs from the main repo's Module 01

| | This folder | `naive-rag/01-chromadb-foundations/` |
| --- | --- | --- |
| Framework | **LangChain** (abstractions hide the plumbing) | **None** - raw ChromaDB + raw Ollama calls |
| Embedding model | `nomic-embed-text` (via Ollama) | `all-MiniLM-L6-v2` (ONNX, bundled with ChromaDB) |
| LLM | `llama3.2:3b` (via Ollama) | (no LLM - Module 01 is retrieval-only) |
| Purpose | Get a feel for Naive RAG through a popular framework | See how the primitives work without a framework |

The two complement each other - LangChain shows you the *ergonomic*
shape of a RAG app, the framework-free module shows you *what
LangChain is doing under the hood*.
