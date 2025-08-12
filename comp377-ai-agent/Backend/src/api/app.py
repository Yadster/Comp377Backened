# backend/src/api/app.py
from __future__ import annotations

import os
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Our agent + ingestion
from src.agent.graph import run_agent
# Ingestion main builds FAISS index; safe to call in dev to rebuild
from src.rag.ingest import main as ingest_main

load_dotenv()  # read Backend/.env

app = FastAPI(title="COMP-377 Accessibility Agent API", version="0.1.0")

# --- CORS for Vite dev server ---
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Schemas ----------
class Source(BaseModel):
    name: str
    lines: List[int]
    chunk_id: Optional[int] = None

class ChatRequest(BaseModel):
    sessionId: str
    message: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    followUps: List[str]
    sessionId: str
    summary: Optional[str] = None

class IngestRequest(BaseModel):
    # Optional explicit files; otherwise reads all .txt from Backend/data
    files: Optional[List[str]] = None


# ---------- Routes ----------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Runs the LangGraph agent with RAG.
    Returns: answer, sources with line ranges, follow-ups, and sessionId.
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Empty message.")
    try:
        result = run_agent(req.message, session_id=req.sessionId)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    return ChatResponse(
        answer=result.get("answer", ""),
        sources=[Source(**s) for s in result.get("sources", [])],
        followUps=result.get("followUps", []),
        sessionId=req.sessionId,
        summary=result.get("summary"),
    )

@app.post("/ingest")
def ingest(body: IngestRequest | None = None):
    """
    DEV ONLY: rebuild the FAISS index.
    If 'files' provided, you can modify ingest.py to accept CLI args;
    otherwise it will read all .txt in Backend/data.
    """
    try:
        # If you kept ingest.main() CLI-only, just call it with no args.
        # For file support, you can extend ingest.py to read sys.argv and
        # here emulate it with subprocess—keeping this simple for now:
        ingest_main()
        return {"status": "ok", "message": "Index rebuilt."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")


@app.get("/")
def root():
    return {
        "name": "COMP-377 Accessibility Agent API",
        "endpoints": {
            "POST /chat": {"body": {"sessionId": "string", "message": "string"}},
            "POST /ingest": {"body": {"files": ["optional.txt"]}},
            "GET /health": {},
        },
    }


# Optional: local dev runner
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)
