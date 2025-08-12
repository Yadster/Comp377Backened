# backend/src/rag/retriever.py
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple, Dict, Any

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]     # .../backend
DATA_DIR = PROJECT_ROOT / "data"                        # where your .txt lives
INDEX_DIR = PROJECT_ROOT / "faiss_index"                # where FAISS was saved in ingest

# --- Embedding provider env (match ingest) ---
EMBEDDINGS_PROVIDER = os.getenv("EMBEDDINGS_PROVIDER", "local").lower()
OPENAI_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/embedding-001")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def _build_embeddings():
    """Build the same embedding function used during ingestion."""
    if EMBEDDINGS_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY not set.")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=OPENAI_MODEL, api_key=OPENAI_API_KEY)

    if EMBEDDINGS_PROVIDER == "gemini":
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY not set.")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=GEMINI_MODEL, google_api_key=GOOGLE_API_KEY)

    # default: local HuggingFace
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def load_vectorstore() -> FAISS:
    load_dotenv()
    if not INDEX_DIR.exists():
        raise FileNotFoundError(f"Vector index not found at {INDEX_DIR}. Run ingestion first.")
    emb = _build_embeddings()
    # allow_dangerous_deserialization is required for FAISS with pickle sidecar
    return FAISS.load_local(str(INDEX_DIR), emb, allow_dangerous_deserialization=True)


def get_retriever(k: int = 5, fetch_k: int = 20, mmr: bool = True):
    """Return a LangChain retriever with MMR by default."""
    vs = load_vectorstore()
    if mmr:
        # 'mmr' improves diversity; fetch_k controls pool size before MMR
        return vs.as_retriever(search_type="mmr", search_kwargs={"k": k, "fetch_k": fetch_k})
    return vs.as_retriever(search_kwargs={"k": k})


# ------- Utilities for computing line spans in the source file --------
def _read_source_text(d: Document) -> Tuple[str, Path]:
    """Read the original file text for a retrieved doc."""
    # Prefer absolute path saved in metadata, else fall back to DATA_DIR / source
    p = Path(d.metadata.get("path") or (DATA_DIR / d.metadata.get("source", "")))
    if not p.exists():
        # Last resort: try just the filename in DATA_DIR
        p = DATA_DIR / Path(d.metadata.get("source", "")).name
    if not p.exists():
        raise FileNotFoundError(f"Cannot locate source file for doc: {d.metadata}")
    text = p.read_text(encoding="utf-8", errors="ignore")
    return text, p


def _line_span_for_chunk(chunk_text: str, full_text: str) -> Tuple[int, int] | None:
    """
    Best-effort locate chunk_text inside full_text and return (start_line, end_line), 1-based.
    Falls back to None if not found.
    """
    # Heuristic anchor: search by the first 160 chars (trim to reduce false negatives)
    anchor = chunk_text[:160]
    pos = full_text.find(anchor)
    if pos == -1:
        # Try smaller anchor
        anchor = chunk_text[:80]
        pos = full_text.find(anchor)
    if pos == -1:
        # Try full text (can be big)
        pos = full_text.find(chunk_text)
    if pos == -1:
        return None

    start = pos
    end = pos + len(chunk_text)

    start_line = full_text.count("\n", 0, start) + 1
    end_line = full_text.count("\n", 0, end) + 1
    return (start_line, end_line)


def attach_line_spans(docs: List[Document]) -> List[Dict[str, Any]]:
    """
    For each retrieved doc, compute a line span against the source file.
    Returns dicts: { "doc": Document, "source": name, "lines": [Lstart, Lend], "path": Path }
    If span not found, falls back to chunk_id metadata.
    """
    out: List[Dict[str, Any]] = []
    cache: Dict[str, str] = {}  # path -> full_text

    for d in docs:
        # Resolve file path & text (with cache)
        try:
            _, path_guess = _read_source_text(d)
        except FileNotFoundError:
            path_guess = DATA_DIR / d.metadata.get("source", "UNKNOWN.txt")

        key = str(path_guess)
        if key not in cache and path_guess.exists():
            cache[key] = path_guess.read_text(encoding="utf-8", errors="ignore")

        full_text = cache.get(key, "")
        span = _line_span_for_chunk(d.page_content, full_text) if full_text else None

        if span is None:
            # fallback: use chunk_id as a pseudo-span
            cid = d.metadata.get("chunk_id", -1)
            span = (cid, cid)

        out.append({
            "doc": d,
            "source": d.metadata.get("source", "unknown.txt"),
            "lines": [int(span[0]), int(span[1])],
            "path": path_guess,
        })

    return out


# ---------- Simple test hook ----------
if __name__ == "__main__":
    r = get_retriever(k=5, fetch_k=20, mmr=True)
    results = r.invoke("What is the definition of disability under the Code?")
    enriched = attach_line_spans(results)
    for e in enriched:
        print(f"{e['source']} L{e['lines'][0]}–{e['lines'][1]} :: {e['doc'].page_content[:120]}...")
