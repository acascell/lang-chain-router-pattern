"""
RAG retriever tool.

On first run, build_vector_store() indexes your documents and saves the FAISS
index to disk. Subsequent runs load from disk.

Swap the loader / splitter / embeddings for whatever suits your data.
"""
import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import OllamaEmbeddings

from src.config import settings


def _get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.llm_model, base_url=settings.ollama_base_url)


def build_vector_store(docs_dir: str = "./docs") -> FAISS:
    """
    Load documents from docs_dir, chunk them, embed, and persist to disk.
    Call this once during your ingestion / setup step.
    """
    loader = DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader)
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(raw_docs)

    embeddings = _get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(settings.vector_store_path)

    print(f"[RAG] Vector store built: {len(chunks)} chunks → {settings.vector_store_path}")
    return vector_store


def load_retriever(k: int = 4) -> VectorStoreRetriever:
    """
    Load an existing FAISS index from disk and return a retriever.
    Raises FileNotFoundError when the index has not been built yet.
    """
    index_path = Path(settings.vector_store_path)
    if not index_path.exists():
        raise FileNotFoundError(
            f"Vector store not found at '{index_path}'. "
            "Run build_vector_store() first."
        )

    embeddings = _get_embeddings()
    vector_store = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vector_store.as_retriever(search_kwargs={"k": k})
