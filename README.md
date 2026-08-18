 # ResearchMate

ResearchMate is a compact, developer-friendly Agentic RAG (Retrieval-Augmented Generation) reference application for exploring and querying PDF research documents.

Purpose / Problem statement
- Researchers often need quick, grounded answers drawn from a set of papers. Search can be brittle and manual summarization is slow.
- ResearchMate lets you upload PDFs, indexes them into a vector store, and uses a lightweight agent to decide when to retrieve documents and produce grounded answers with source citations.

Key features
- Upload one or more PDFs and index them (PyMuPDF → chunking → embeddings → ChromaDB)
- Agentic decision layer that decides whether retrieval is necessary
- Retrieval: query embedding → nearest-neighbor search → top-k chunks with metadata
- Grounded generation: constructs a prompt with retrieved context and calls a configured LLM (Gemini) to produce answers constrained to the context
- Simple React UI for uploads and multi-turn Q&A
- Tests covering ingestion, retrieval, agent decisions, and generation (mocked)

<!-- Architecture

```mermaid
flowchart LR
	U[User]
	U -->|uploads PDFs| FE[Frontend (Vite + React)]
	FE --> |POST /files/upload| BE(FastAPI Backend)
	BE -->|save PDFs| UploadDir[(backend/data/uploads)]
	BE -->|extract & chunk| Ingest[Ingestion]
	Ingest -->|embed chunks| Emb[Embeddings (local)]
	Emb -->|store vectors| Chroma[ChromaDB]
	U -->|ask question| FE
	FE -->|POST /qa/ask| BE
	BE -->|agent decision| Agent
	Agent -->|retrieve_documents| Chroma
	Chroma -->|top-k chunks| Agent
	Agent -->|generate_answer (grounded)| Gemini[Gemini LLM (optional)]
	Gemini -->|answer| Agent
	Agent -->|response| BE --> FE --> U
``` -->

Tech stack
- Frontend: React + Vite
- Backend: Python 3.10+, FastAPI, Uvicorn
- PDF parsing: PyMuPDF
- Embeddings: local `sentence-transformers` (all-MiniLM-L6-v2) by default
- Vector store: ChromaDB (duckdb+parquet persistence)
- LLM: Google Gemini (configurable; optional) via REST
- Tests: pytest (mocks external calls)

RAG pipeline (implemented)
1. PDF upload → saved to `backend/data/uploads`
2. Text extraction per page using PyMuPDF
3. Chunk text per page (character-based splitter with overlap)
4. Compute embeddings locally (SentenceTransformers)
5. Store vectors + metadata (source filename, page number, chunk index) in ChromaDB
6. Retrieval: embed query → Chroma nearest-neighbor search → return top-k chunks with metadata
7. Generation: build a grounded prompt that includes retrieved chunks and call LLM; model instructed to answer only using provided context

Agentic RAG workflow (implemented)
- A small deterministic agent decides whether to retrieve based on simple heuristics (keywords, question length, factoid detection).
- If retrieval is needed the agent retrieves top-k, assesses sufficiency (simple char-count heuristic), optionally re-queries with expanded prompt, then runs grounded generation.
- Agent logs decisions and steps for traceability.

Project structure (high level)
- `backend/`
	- `app/main.py` — FastAPI application and router registration
	- `app/api/files.py` — upload endpoint and ingestion trigger
	- `app/api/qa.py` — QA endpoint wired to the agent
	- `app/services/` — modular services: `rag.py` (ingestion), `retrieval.py`, `generation.py`, `agent.py`, `vectorstore.py`, `embeddings.py`
	- `app/utils/pdf_utils.py` — PyMuPDF text extraction
	- `tests/` — pytest tests (mocks external calls)
- `frontend/` — Vite + React app (`src/App.jsx`, `src/styles.css`)

Environment variables (see `backend/.env.example`)
- `GEMINI_API_KEY` — (optional) Gemini API key for grounded generation; do NOT commit this to source control
- `GEMINI_MODEL` — (optional) model id (default set in config)
- `CHROMA_DB_DIR` — directory used by ChromaDB to persist vectors
- `VITE_API_URL` — frontend -> backend base URL

Local setup (backend)
1. Create virtualenv and install dependencies (Windows example):
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
2. Copy and edit env: `copy .env.example .env` and set `GEMINI_API_KEY` only if you want to enable Gemini
3. Run the backend:
```bash
uvicorn backend.app.main:app --reload --port 8000
```

Local setup (frontend)
```bash
cd frontend
npm install
npm run dev
```

Running tests
```bash
cd backend
.venv\Scripts\activate
pytest -q
```

Example questions
- Retrieval unnecessary (freeform):
	- "What is the capital of France?"
- Retrieval necessary (document-related):
	- "According to the uploaded research paper, what dataset was used?"
- Not found in documents:
	- "What is the exact provenance of figure 7 in the uploaded paper?" (if not present, agent should say it cannot find the answer)

Limitations
- This is a reference/demo implementation, not tuned for production-scale usage.
- Chunking uses a simple character-based splitter; semantic splitters would improve precision.
- Agent heuristics are deterministic and simple — consider a learned classifier for better decision-making.
- Gemini integration depends on valid API credentials and may incur cost; tests mock this behavior.

Future improvements
- Add semantic sentence-aware chunking and optional OCR for scanned PDFs.
- Add configurable retriever scoring and expose relevance scores to the UI.
- Replace heuristics with a small prompt-based or classifier-based retrieval decision step.
- Add authentication, rate-limiting, and background indexing for large collections.

Contact / Contributing
- See `CONTRIBUTING.md` for basic guidelines.

---
Keep changes minimal and readable; this README reflects the currently implemented features and known limitations.
