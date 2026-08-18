from fastapi import APIRouter

from .files import router as files_router
from .qa import router as qa_router

api_router = APIRouter()
api_router.include_router(files_router)
api_router.include_router(qa_router)
