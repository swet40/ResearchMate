from typing import Dict, Any, List, Optional
import logging

from app.services.retrieval import retrieve
from app.services.generation import generate_answer, generate_freeform
from app.core.config import settings

logger = logging.getLogger("researchmate.agent")
logger.setLevel(logging.DEBUG)

# Simple deterministic heuristics for deciding whether to retrieve documents
_DOC_KEYWORDS = [
    "according to",
    "in the paper",
    "in the document",
    "uploaded",
    "paper",
    "dataset",
    "experiment",
    "results",
    "figure",
    "table",
    "method",
    "methods",
    "cite",
    "references",
]


def _should_retrieve(question: str) -> bool:
    q = (question or "").lower()
    for kw in _DOC_KEYWORDS:
        if kw in q:
            return True
    # short factoid heuristic: simple questions that likely don't need document retrieval
    factoid_starters = ["what is the capital", "who is", "when was", "what year", "define "]
    for fs in factoid_starters:
        if fs in q:
            return False
    # default conservative choice: require retrieval for long or conditional questions
    if len(q.split()) > 15:
        return True
    return False


def retrieve_documents(query: str, k: Optional[int] = None) -> Dict[str, Any]:
    return retrieve(query, k=k)


def generate_answer_from_context(question: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
    return generate_answer(question, context)


def run_agent(question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
    """Simple agent orchestration.

    Steps:
    - Decide whether to retrieve
    - If not, call freeform generator
    - If yes, retrieve, evaluate sufficiency, optionally retrieve again
    - Generate grounded answer

    Returns a dict containing: `agent_log`, `retrieval`, `generation`.
    """
    logs: List[str] = []
    logs.append(f"Agent received question: {question}")

    need_retrieval = _should_retrieve(question)
    logs.append(f"Decision: retrieval_needed={need_retrieval}")

    top_k = top_k or settings.default_top_k

    if not need_retrieval:
        logs.append("Skipping retrieval; using freeform generation.")
        gen = generate_freeform(question)
        logs.append("Freeform generation completed.")
        return {"agent_log": logs, "retrieval": {"results": [], "count": 0}, "generation": gen}

    # Step 1: initial retrieval
    logs.append(f"Performing initial retrieval with top_k={top_k}")
    retrieval1 = retrieve_documents(question, k=top_k)
    cnt1 = retrieval1.get("count", 0)
    logs.append(f"Initial retrieval returned {cnt1} chunks")

    # Evaluate sufficiency: simple heuristics
    docs_text = "".join([r.get("document", "") for r in retrieval1.get("results", [])])
    total_chars = len(docs_text)
    logs.append(f"Total retrieved characters: {total_chars}")

    sufficient = cnt1 >= 1 and total_chars >= 300
    if sufficient:
        logs.append("Retrieved context assessed as sufficient.")
        gen = generate_answer_from_context(question, retrieval1.get("results", []))
        logs.append("Generation completed using initial retrieval.")
        return {"agent_log": logs, "retrieval": retrieval1, "generation": gen}

    # Otherwise, try second retrieval with expanded query and larger k
    logs.append("Retrieved context insufficient; performing second retrieval with expanded query.")
    expanded_query = question + " " + "Find sections in the uploaded documents that directly answer the question."
    retrieval2 = retrieve_documents(expanded_query, k=top_k * 2)
    cnt2 = retrieval2.get("count", 0)
    logs.append(f"Second retrieval returned {cnt2} chunks")

    docs_text2 = "".join([r.get("document", "") for r in retrieval2.get("results", [])])
    total_chars2 = len(docs_text2)
    logs.append(f"Total retrieved characters after second retrieval: {total_chars2}")

    if cnt2 >= 1 and total_chars2 >= 200:
        logs.append("Second retrieval context assessed as sufficient.")
        gen = generate_answer_from_context(question, retrieval2.get("results", []))
        logs.append("Generation completed using second retrieval.")
        return {"agent_log": logs, "retrieval": retrieval2, "generation": gen}

    # As a fallback, generate using whatever was retrieved (if any), or freeform if none
    if cnt2 > 0:
        logs.append("Fallback: generating using whatever context was retrieved in second pass.")
        gen = generate_answer_from_context(question, retrieval2.get("results", []))
        logs.append("Fallback generation completed.")
        return {"agent_log": logs, "retrieval": retrieval2, "generation": gen}

    # No retrieval results at all
    logs.append("No documents found after retrieval attempts; falling back to freeform generation.")
    gen = generate_freeform(question)
    logs.append("Freeform generation completed as final fallback.")
    return {"agent_log": logs, "retrieval": {"results": [], "count": 0}, "generation": gen}

*** End Patch