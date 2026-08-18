from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.services.agent import run_agent

router = APIRouter(prefix="/qa", tags=["qa"])


class QARequest(BaseModel):
    question: str
    top_k: Optional[int] = None


@router.post("/ask")
async def ask_question(req: QARequest):
    """Run retrieval and generation: return a grounded answer plus sources.

    If Gemini is not configured, the endpoint returns retrieval results only.
    """
    q = (req.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Empty question")

    # Use the agent to decide and orchestrate retrieval + generation
    result = run_agent(q, top_k=req.top_k)
    return {"query": q, **result}
