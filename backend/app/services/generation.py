from typing import List, Dict, Any
import requests
from app.core.config import settings


def _build_prompt(question: str, retrieved: List[Dict[str, Any]]) -> str:
    """Construct a grounded prompt for the LLM using the retrieved chunks.

    Each chunk is provided with explicit metadata so the model can cite sources.
    """
    header = (
        "You are an assistant that answers questions using ONLY the provided context.\n"
        "Do NOT use any external knowledge beyond the context. If the answer is not contained in the context, say:\n"
        '"I cannot find the answer in the provided documents."\n\n'
        "Citations must use the exact source metadata supplied and must not be invented."
    )

    context_blocks = []
    for i, item in enumerate(retrieved, start=1):
        meta = item.get("metadata", {})
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        chunk_index = meta.get("chunk_index", "?")
        header_line = f"[[SOURCE {i} | file={source} | page={page} | chunk={chunk_index}]]"
        text = item.get("document", "")
        context_blocks.append(f"{header_line}\n{text}\n")

    context = "\n---\n".join(context_blocks)

    prompt = (
        header
        + "\n\nCONTEXT:\n"
        + context
        + "\n\nQUESTION:\n"
        + question
        + "\n\nINSTRUCTIONS:\n"
        + (
            "Answer using ONLY the context above. If the context does not contain enough information,"
            " state clearly that you cannot find the answer. When citing, refer to sources using the"
            " exact file and page metadata provided (for example: file.pdf page 3). Do NOT invent sources."
        )
    )
    return prompt


def _call_gemini(prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
    """Call Google Generative Language API (Gemini) to generate text from prompt.

    This function requires `GEMINI_API_KEY` in environment or settings.
    The endpoint used is: {gemini_api_base}/{gemini_model}:generate
    """
    if not settings.gemini_api_key or not settings.gemini_model:
        raise RuntimeError("Gemini API key or model not configured. Set GEMINI_API_KEY and gemini_model in .env")

    url = f"{settings.gemini_api_base}/{settings.gemini_model}:generate"
    headers = {
        "Authorization": f"Bearer {settings.gemini_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "prompt": {"text": prompt},
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }

    resp = requests.post(url, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # Try multiple response shapes for compatibility
    if "candidates" in data and isinstance(data["candidates"], list) and data["candidates"]:
        return data["candidates"][0].get("output", "")
    if "output" in data:
        return data["output"]
    # vertex ai newer responses may provide 'choices'
    if "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {}).get("content", "")

    return str(data)


def generate_answer(question: str, retrieved: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run the RAG generation: build prompt, call Gemini, parse sources.

    Returns: {"answer": str, "sources": [{"file":..., "pages": [...]}, ...]}
    """
    if not retrieved:
        return {"answer": "No relevant documents found to answer this question.", "sources": []}

    prompt = _build_prompt(question, retrieved)

    try:
        output = _call_gemini(prompt)
    except Exception as e:
        return {"answer": "Generation failed: " + str(e), "sources": []}

    # Extract sources referenced in metadata from retrieved items
    sources = {}
    for item in retrieved:
        meta = item.get("metadata", {})
        fname = meta.get("source", "unknown")
        page = meta.get("page")
        if fname not in sources:
            sources[fname] = set()
        if page is not None:
            sources[fname].add(int(page) if isinstance(page, int) or (isinstance(page, str) and page.isdigit()) else page)

    sources_list = [{"file": k, "pages": sorted(list(v))} for k, v in sources.items()]

    return {"answer": output, "sources": sources_list}


def generate_freeform(question: str, max_tokens: int = 512) -> Dict[str, Any]:
    """Generate a direct answer without grounding (for general questions).

    This is used when the agent decides retrieval is unnecessary.
    """
    system_prompt = (
        "You are a helpful assistant. Answer the question concisely and accurately.\n"
        "If you don't know, say you don't know. Do not invent sources."
    )
    prompt = system_prompt + "\n\nQUESTION:\n" + question

    try:
        output = _call_gemini(prompt, max_tokens=max_tokens, temperature=0.0)
    except Exception as e:
        return {"answer": "Generation failed: " + str(e)}

    return {"answer": output}
*** End Patch