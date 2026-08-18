"""Document ingestion pipeline.

This module implements a modular ingestion flow:

PDF -> text extraction -> chunking -> embeddings -> ChromaDB

Functions:
- `index_documents(file_paths)` : main entrypoint for ingesting a list of PDF paths.
- `query_agent(question)`     : placeholder for later agentic QA flow.
"""
from typing import List, Dict
import os
from uuid import uuid4

from app.utils.pdf_utils import extract_text_from_pdf
from app.services.embeddings import embed_texts
from app.services.vectorstore import get_or_create_collection, add_vectors


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []
    text = text.replace("\n", " ")
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end >= length:
            break
        start = end - overlap
    return chunks


def index_documents(file_paths: List[str]) -> Dict:
    """Index a list of PDF file paths into ChromaDB.

    Returns a summary dict with counts and per-file errors if any.
    """
    collection = get_or_create_collection("researchmate_docs")

    total_chunks = 0
    indexed_files = []
    errors = []

    for fp in file_paths:
        filename = os.path.basename(fp)
        try:
            pages = extract_text_from_pdf(fp)
        except Exception as e:
            errors.append({"file": filename, "error": f"PDF read error: {e}"})
            continue

        docs = []
        metadatas = []
        ids = []

        for page_idx, page_text in enumerate(pages, start=1):
            if not page_text or not page_text.strip():
                continue
            page_chunks = chunk_text(page_text)
            for chunk_idx, chunk in enumerate(page_chunks):
                if not chunk:
                    continue
                doc_id = str(uuid4())
                ids.append(doc_id)
                docs.append(chunk)
                metadatas.append({
                    "source": filename,
                    "page": page_idx,
                    "chunk_index": chunk_idx,
                })

        if not docs:
            errors.append({"file": filename, "error": "No extractable text"})
            continue

        # generate embeddings for all chunks
        embeddings = embed_texts(docs)

        # add to vectorstore
        add_vectors(collection, ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)

        total_chunks += len(docs)
        indexed_files.append({"file": filename, "chunks": len(docs)})

    return {"total_indexed_chunks": total_chunks, "files": indexed_files, "errors": errors}


def query_agent(question: str):
    # Placeholder for the agentic QA flow (decide retrieval -> retrieve -> generate)
    return {"answer": "Agent not implemented yet.", "sources": []}
