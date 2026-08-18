"""Embeddings wrapper.

By default this uses a local SentenceTransformers model for embeddings
(`all-MiniLM-L6-v2`) so the pipeline works end-to-end without external
API keys. If `GEMINI_API_KEY` is provided, this module can be extended
to use Gemini embeddings instead (not implemented here).
"""
from app.core.config import settings

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    raise ImportError("sentence-transformers is required for local embeddings. Install via requirements.txt")

_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts):
    """Return a list of vector embeddings for the input texts."""
    if not texts:
        return []
    vectors = _MODEL.encode(list(texts), show_progress_bar=False)
    # Convert to plain Python lists
    return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vectors]
