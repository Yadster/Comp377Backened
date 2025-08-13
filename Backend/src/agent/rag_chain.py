# backend/src/agent/rag_chain.py
from __future__ import annotations

import os
from typing import Dict, Any, List

from dotenv import load_dotenv
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

from src.rag.retriever import get_retriever, attach_line_spans
from src.agent.prompts import SYSTEM_PROMPT, build_user_prompt, render_context


def _build_llm():
    """Gemini chat LLM with API key from .env"""
    load_dotenv()
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set in Backend/.env")

    model_name = os.getenv("LLM_MODEL", "gemini-1.5-flash")
    # Use low temperature for grounded, consistent answers
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=google_api_key,
        temperature=0.2,
        convert_system_message_to_human=True,  # keeps behavior consistent across providers
    )


def _format_context(docs_enriched: List[dict]) -> str:
    """
    Convert retrieved docs + spans into a context block for the prompt.
    """
    snippets = []
    for e in docs_enriched:
        snippets.append({
            "source": e["source"],
            "lines": e["lines"],
            "content": e["doc"].page_content,
        })
    return render_context(snippets)


def _extract_sources(docs_enriched: List[dict]) -> List[Dict[str, Any]]:
    """
    Return a clean list of sources with names + line ranges for the API response.
    """
    out = []
    for e in docs_enriched:
        out.append({
            "name": e["source"],
            "lines": e["lines"],
            "chunk_id": e["doc"].metadata.get("chunk_id"),
        })
    # Deduplicate by (name, lines)
    unique = {(s["name"], tuple(s["lines"])): s for s in out}
    return list(unique.values())


def _build_followups(question: str) -> List[str]:
    """
    Simple static follow-ups (swap to an LLM call later if you like).
    """
    return [
        "What documentation should I provide for an accommodation request?",
        "What are the timelines and interim accommodations if there are delays?",
        "How do dispute resolution processes work in education settings?",
    ]


def answer_question(question: str, k: int = 5) -> Dict[str, Any]:
    """
    Main entry: retrieve -> format -> LLM -> return JSON {answer, sources, followUps}.
    """
    # 1) Retrieve with MMR
    retriever = get_retriever(k=k, fetch_k=20, mmr=True)
    docs: List[Document] = retriever.invoke(question)

    # 2) Add line spans for citations
    enriched = attach_line_spans(docs)

    # 3) Build prompt (system + human with rendered context)
    context_block = _format_context(enriched)
    user_prompt = build_user_prompt(question, context_block)

    llm = _build_llm()
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template("{user_input}"),
    ])
    chain = prompt | llm

    # 4) Invoke LLM
    resp = chain.invoke({"user_input": user_prompt})
    answer_text = getattr(resp, "content", str(resp)).strip()

    # 5) Ship a clean payload
    return {
        "answer": answer_text,
        "sources": _extract_sources(enriched),
        "followUps": _build_followups(question),
    }


# ----- Local test -----
if __name__ == "__main__":
    out = answer_question("What is the definition of disability under the Code?")
    print(out["answer"])
    print("\nSources:", out["sources"])
    print("\nFollow-ups:", out["followUps"])
