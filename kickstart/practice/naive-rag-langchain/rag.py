from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


# 1. Configure paths
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = str(BASE_DIR / "chroma_db")

# 2. Initialize embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 3. Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="programming_languages",
    embedding_function=embeddings,
    persist_directory=DB_DIR,
)

# 4. Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

# 5. Initialize chat model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# 6. Define prompt
prompt = ChatPromptTemplate.from_template("""
You are a retrieval-augmented assistant.

Answer using only the information explicitly
present in the provided context.

Rules:
1. Do not introduce external knowledge.
2. Do not make assumptions beyond the context.
3. If the input is a keyword, explain its relevance
   using only the retrieved documents.
4. If the context does not contain sufficient
   information, say:
   "I don't know based on the provided documents."

Context:
{context}

User Input:
{question}
""")

# 7. Accept user question
question = input("Ask a question: ")

# 8. Retrieve relevant documents
retrieved_docs = retriever.invoke(question)

print("\nRetrieved Documents:")

for doc in retrieved_docs:
    print(f"Source: {doc.metadata['source']}")
    print(f"Content: {doc.page_content}")

# 9. Prepare context
context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

# 10. Generate answer
messages = prompt.invoke({
    "context": context,
    "question": question
})

response = llm.invoke(messages)

print("\nGenerated Answer:")
print(response.content)

print("\nSimilarity Search Results:")

results = vector_store.similarity_search_with_score(
    query=question,
    k=3
)

for doc, score in results:
    print(f"Source: {doc.metadata['source']}")
    print(f"Distance: {score:.4f}")
    print()
