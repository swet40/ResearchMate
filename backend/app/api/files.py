from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from pathlib import Path
from app.services.rag import index_documents

router = APIRouter(prefix="/files", tags=["files"])

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """Save uploaded PDFs and run ingestion/indexing.

    Returns uploaded filenames and indexing summary.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    saved_paths = []
    errors = []
    for f in files:
        safe_name = Path(f.filename).name
        dest = UPLOAD_DIR / safe_name
        try:
            contents = await f.read()
            dest.write_bytes(contents)
            saved_paths.append(str(dest))
        except Exception as e:
            errors.append({"filename": f.filename, "error": str(e)})

    if not saved_paths and errors:
        raise HTTPException(status_code=500, detail={"errors": errors})

    # Run ingestion (synchronous): extract, chunk, embed, store
    index_result = index_documents(saved_paths)

    return {"uploaded": [Path(p).name for p in saved_paths], "index_result": index_result, "errors": errors}
