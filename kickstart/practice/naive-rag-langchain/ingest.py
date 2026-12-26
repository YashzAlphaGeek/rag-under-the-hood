from pathlib import Path

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = str(BASE_DIR / "chroma_db")

# 1. Load documents
documents = []
document_ids = []

print(f"Looking for documents in: {DATA_DIR}")

for file in sorted(DATA_DIR.glob("*.txt")):
    text = file.read_text(encoding="utf-8")

    documents.append(
        Document(
            page_content=text,
            metadata={"source": file.name}
        )
    )

    document_ids.append(file.stem)

print(f"Loaded {len(documents)} documents")

# Validate documents
if not documents:
    raise ValueError(
        f"No .txt documents found in {DATA_DIR}"
    )

# 2. Initialize embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 3. Initialize persistent vector database
vector_store = Chroma(
    collection_name="programming_languages",
    embedding_function=embeddings,
    persist_directory=DB_DIR,
)

# 4. Generate embeddings and store documents
vector_store.add_documents(
    documents=documents,
    ids=document_ids,
)

print("Documents indexed successfully!")