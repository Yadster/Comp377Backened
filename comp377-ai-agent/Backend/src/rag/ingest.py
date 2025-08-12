# backend/src/rag/ingest.py
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Optional imports are handled inside builders so you can switch providers easily.


# ---------------------------
# Paths & config
# ---------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]    # .../backend
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / "faiss_index"

# Chunking targets: ~800–1200 tokens with ~150–200 overlap
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Embedding provider: local | openai | gemini
EMBEDDINGS_PROVIDER = os.getenv("EMBEDDINGS_PROVIDER", "local").lower()

# OpenAI
OPENAI_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Gemini
GEMINI_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/embedding-001")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------
# Loading & splitting
# ---------------------------
def discover_files(cli_paths: List[str] | None) -> List[Path]:
    """Return list of source files (from CLI or DATA_DIR)."""
    if cli_paths:
        files = [Path(p).resolve() for p in cli_paths]
    else:
        files = sorted(DATA_DIR.glob("*.txt"))
    return files


def load_documents(files: List[Path]) -> List[Document]:
    """Load plain text files into LangChain Documents with source metadata."""
    docs: List[Document] = []
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"Missing file: {f}")
        text = f.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            _log(f"[warn] Skipping empty file: {f.name}")
            continue
        docs.append(Document(page_content=text, metadata={"source": f.name, "path": str(f)}))
    if not docs:
        raise FileNotFoundError("No valid .txt documents found to ingest.")
    return docs


def split_into_chunks(docs: List[Document]) -> List[Document]:
    """Chunk documents using a tiktoken-aware splitter."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n", "\n", ". ", "? ", "! ", "; ",
            ": ", ", ", " ", ""
        ],
    )
    chunks = splitter.split_documents(docs)
    for i, d in enumerate(chunks):
        d.metadata["chunk_id"] = i
        d.metadata["chunk_size"] = len(d.page_content)
    return chunks


# ---------------------------
# Embedding provider builders
# ---------------------------
def build_embeddings_local():
    """Local embeddings: no API keys, great for dev."""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def build_embeddings_openai():
    """OpenAI embeddings."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Put it in backend/.env")
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=OPENAI_MODEL, api_key=OPENAI_API_KEY)


def build_embeddings_gemini():
    """Gemini embeddings via API key (avoids ADC)."""
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not set. Put it in backend/.env")
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=GEMINI_MODEL, google_api_key=GOOGLE_API_KEY)


def build_embeddings():
    if EMBEDDINGS_PROVIDER == "openai":
        _log(f"[i] Using OpenAI embeddings: {OPENAI_MODEL}")
        return build_embeddings_openai()
    if EMBEDDINGS_PROVIDER == "gemini":
        _log(f"[i] Using Gemini embeddings: {GEMINI_MODEL}")
        return build_embeddings_gemini()
    # default: local
    _log("[i] Using local embeddings: sentence-transformers/all-MiniLM-L6-v2")
    return build_embeddings_local()


# ---------------------------
# Vector store
# ---------------------------
def build_faiss_index(chunks: List[Document], embeddings) -> FAISS:
    return FAISS.from_documents(chunks, embeddings)


def persist_index(vs: FAISS) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(INDEX_DIR))
    _log(f"[ok] Saved FAISS index to: {INDEX_DIR}")


# ---------------------------
# Main
# ---------------------------
def main():
    load_dotenv()  # load .env from backend/
    cli_files = sys.argv[1:] if len(sys.argv) > 1 else None

    # 1) Discover & load
    files = discover_files(cli_files)
    if not files:
        raise FileNotFoundError(f"No .txt files found in {DATA_DIR}.")
    _log("Loading documents…")
    docs = load_documents(files)
    _log(f"Loaded {len(docs)} document(s).")

    # 2) Chunk
    _log(f"Chunking… (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = split_into_chunks(docs)
    _log(f"Created {len(chunks)} chunks.")

    # 3) Embeddings
    _log("Building embeddings…")
    embeddings = build_embeddings()

    # 4) Vector store
    _log("Building FAISS index…")
    vs = build_faiss_index(chunks, embeddings)

    # 5) Persist
    persist_index(vs)
    _log("[done] Ingestion complete.")


if __name__ == "__main__":
    main()
