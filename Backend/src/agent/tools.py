# backend/src/agent/tools.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_core.documents import Document

from src.rag.retriever import get_retriever, attach_line_spans

# Rebuild the same data dir logic for quoting
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../backend
DATA_DIR = PROJECT_ROOT / "data"


def search_policy(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Run an MMR search over the FAISS index and return enriched results:
      [{ "source": str, "lines": [start,end], "content": str, "chunk_id": int, "path": Path }, ...]
    """
    load_dotenv()
    retriever = get_retriever(k=k, fetch_k=20, mmr=True)
    docs: List[Document] = retriever.invoke(query)
    enriched = attach_line_spans(docs)

    # Normalize output for downstream usage
    out: List[Dict[str, Any]] = []
    for e in enriched:
        out.append({
            "source": e["source"],
            "lines": e["lines"],                 # [Lstart, Lend] (or [cid,cid] fallback)
            "content": e["doc"].page_content,    # chunk text
            "chunk_id": e["doc"].metadata.get("chunk_id"),
            "path": str(e["path"]),
        })
    return out


def quote(source_or_path: str, start_line: int, end_line: int) -> str:
    """
    Return a verbatim quote from the source file within [start_line, end_line] (1-based, inclusive).
    If the file path is not absolute, we'll look it up in DATA_DIR.
    """
    p = Path(source_or_path)
    if not p.exists():
        p = DATA_DIR / Path(source_or_path).name
    if not p.exists():
        return f"[quote-error] Could not find file: {source_or_path}"

    text = p.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    s = max(1, int(start_line))
    e = min(len(lines), int(end_line))
    if s > e:
        return "[quote-error] Invalid line range."

    # Join with newlines and prepend a minimal header
    body = "\n".join(lines[s-1:e])
    return f"{p.name} L{s}-{e}\n{body}"
