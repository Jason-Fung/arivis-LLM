"""
ChromaDB vector store: build, persist, load, and query.
"""

from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "arivis_docs"
EMBEDDING_MODEL = str(ROOT / "models" / "all-MiniLM-L6-v2")

_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Lazy-load the embedding model (cached across calls)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings


def build_vectorstore(docs: list[Document]) -> Chroma:
    """Embed documents and persist to ChromaDB on disk."""
    print(f"[vectorstore] Embedding {len(docs)} documents with {EMBEDDING_MODEL}...")
    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME,
    )
    print(f"[vectorstore] Persisted to {CHROMA_DIR}")
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load the persisted ChromaDB vector store."""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"ChromaDB not found at {CHROMA_DIR}. "
            "Run the 'Build Index' step first."
        )
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def retrieve(
    query: str,
    vectorstore: Chroma | None = None,
    k: int = 8,
    where_filter: dict | None = None,
) -> list[Document]:
    """Run similarity search, optionally with metadata filter.

    Args:
        query: User's search query.
        vectorstore: Pre-loaded Chroma instance (loads from disk if None).
        k: Number of results to return.
        where_filter: ChromaDB metadata filter dict, e.g.
            {"source_type": {"$in": ["operator", "example_pipeline"]}}
    """
    if vectorstore is None:
        vectorstore = load_vectorstore()

    kwargs = {"k": k}
    if where_filter:
        kwargs["filter"] = where_filter

    return vectorstore.similarity_search(query, **kwargs)


def delete_vectorstore():
    """Delete the persisted ChromaDB directory and reset the embedding cache."""
    import shutil
    global _embeddings
    _embeddings = None  # force re-init on next use
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
        print(f"[vectorstore] Deleted {CHROMA_DIR}")
