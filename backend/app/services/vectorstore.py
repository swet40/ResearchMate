"""ChromaDB vectorstore wrapper.

Implements a small wrapper around ChromaDB client to persist vectors and
perform nearest-neighbor queries.
"""
import os
from typing import List, Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from app.core.config import settings


# Initialize a single Chroma client with a persistent directory
_PERSIST_DIR = os.path.abspath(settings.chroma_db_dir)
os.makedirs(_PERSIST_DIR, exist_ok=True)
_CHROMA_CLIENT = chromadb.Client(ChromaSettings(chroma_db_impl="duckdb+parquet", persist_directory=_PERSIST_DIR))


def get_or_create_collection(name: str):
    return _CHROMA_CLIENT.get_or_create_collection(name=name)


def add_vectors(collection, ids: List[str], documents: List[str], metadatas: List[dict], embeddings: List[List[float]]):
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    try:
        _CHROMA_CLIENT.persist()
    except Exception:
        # some chroma setups persist automatically
        pass


def query_vectors(collection, query_vector: List[float], k: int = 5) -> Any:
    res = collection.query(query_embeddings=[query_vector], n_results=k, include=["metadatas", "documents", "ids"])
    return res
