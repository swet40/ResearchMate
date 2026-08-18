from typing import List, Dict, Any
from app.services.embeddings import embed_texts
from app.services.vectorstore import get_or_create_collection, query_vectors
from app.core.config import settings


def retrieve(query: str, k: int | None = None) -> Dict[str, Any]:
    """Retrieve top-k relevant chunks for a natural language query.

    Returns a dict with `results` (list of items) and `count`.
    Each item contains `id`, `document`, and `metadata` (source, page, chunk_index).
    """
    k = k or settings.default_top_k
    if not query or not query.strip():
        return {"results": [], "count": 0, "message": "Empty query"}

    # Embed the query
    embeddings = embed_texts([query])
    if not embeddings:
        return {"results": [], "count": 0, "message": "Embedding failed"}

    qvec = embeddings[0]

    # Open collection
    collection = get_or_create_collection("researchmate_docs")

    # Quick check: if no vectors exist, return empty
    try:
        info = collection.get(include=["ids"])
        ids_list = info.get("ids", [])
        if not ids_list or not ids_list[0]:
            return {"results": [], "count": 0, "message": "No documents indexed"}
    except Exception:
        # if get fails or collection empty, return no results
        pass

    # Query the vectorstore
    res = query_vectors(collection, qvec, k=k)
    if not res:
        return {"results": [], "count": 0}

    # chroma returns lists per input query; we used single query so take first row
    metadatas = res.get("metadatas", [[]])[0]
    documents = res.get("documents", [[]])[0]
    ids = res.get("ids", [[]])[0] if res.get("ids") else [None] * len(documents)

    results: List[Dict[str, Any]] = []
    for i, doc in enumerate(documents):
        meta = metadatas[i] if i < len(metadatas) else {}
        results.append({
            "id": ids[i] if i < len(ids) else None,
            "document": doc,
            "metadata": meta,
        })

    return {"results": results, "count": len(results)}
