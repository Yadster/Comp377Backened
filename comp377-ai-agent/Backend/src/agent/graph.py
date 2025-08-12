# backend/src/agent/graph.py
from __future__ import annotations

import os
from typing import TypedDict, List, Dict, Any

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_google_genai import ChatGoogleGenerativeAI

from src.agent.tools import search_policy, quote  # noqa: F401 (quote is optional, but exported as a tool)
from src.agent.prompts import SYSTEM_PROMPT, build_user_prompt, render_context


# =========================
# State schema
# =========================
class AgentState(TypedDict, total=False):
    session_id: str
    question: str
    route: str                   # "policy_lookup" | "fallback_chat" (debug/trace)
    summary: str                 # rolling conversation memory
    snippets: List[Dict[str, Any]]   # raw retrieved chunks
    selected: List[int]          # chosen snippet indices
    answer: str
    sources: List[Dict[str, Any]]
    followUps: List[str]


# =========================
# LLM builder (Gemini)
# =========================
def build_llm(model_env_var: str = "LLM_MODEL",
              default_model: str = "gemini-1.5-flash",
              temp: float = 0.2) -> ChatGoogleGenerativeAI:
    load_dotenv()
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is not set in Backend/.env")
    model = os.getenv(model_env_var, default_model)
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=key,
        temperature=temp,
        convert_system_message_to_human=True,
    )


# =========================
# Router (returns dict state)
# =========================
def _classify(question: str) -> str:
    q = (question or "").lower().strip()
    smalltalk = {"hello", "hi", "hey", "how are you", "tell me a joke", "weather"}
    return "fallback_chat" if any(kw in q for kw in smalltalk) else "policy_lookup"


def router(state: AgentState) -> AgentState:
    route = _classify(state.get("question", ""))
    return {**state, "route": route}


def route_edge(state: AgentState) -> str:
    # MUST return a string key that matches the mapping in add_conditional_edges
    return state.get("route") or _classify(state.get("question", ""))


# =========================
# Retrieve
# =========================
def retrieve(state: AgentState) -> AgentState:
    from src.rag.retriever import get_retriever, attach_line_spans
    question = state["question"]
    retriever = get_retriever(k=5, fetch_k=20, mmr=True)
    docs = retriever.invoke(question)
    enriched = attach_line_spans(docs)
    # normalize for downstream use
    snippets = [{
        "source": e["source"],
        "lines": e["lines"],
        "content": e["doc"].page_content,
        "chunk_id": e["doc"].metadata.get("chunk_id"),
        "path": str(e["path"]),
    } for e in enriched]
    return {**state, "snippets": snippets}


# =========================
# Reason (internal snippet selection)
# =========================
def reason(state: AgentState) -> AgentState:
    llm = build_llm(temp=0.0)

    # Build a compact candidate list
    cands = []
    for i, s in enumerate(state.get("snippets", [])):
        src = s["source"]
        L1, L2 = s["lines"]
        preview = s["content"][:300].replace("\n", " ")
        cands.append(f"[{i}] {src} L{L1}-{L2} :: {preview}")

    instr = (
        "You are choosing the most relevant context snippets for a RAG answer. "
        "Given the user question and the list of candidates below, return a JSON list of up to 3 integer indices "
        "that best support a factual, grounded answer. Only return the JSON list, nothing else.\n\n"
        f"QUESTION:\n{state.get('question','')}\n\nCANDIDATES:\n" + "\n".join(cands)
    )

    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(
            "You output ONLY valid JSON, no prose, no code fences, no comments."
        ),
        HumanMessagePromptTemplate.from_template("{input}")
    ])
    chain = prompt | llm
    resp = chain.invoke({"input": instr})
    raw = getattr(resp, "content", "[]").strip()

    import json
    try:
        indices = json.loads(raw)
        if not isinstance(indices, list):
            indices = []
        indices = [int(i) for i in indices if isinstance(i, int) or (isinstance(i, str) and i.isdigit())]
        indices = [i for i in indices if 0 <= i < len(state.get("snippets", []))]
        indices = indices[:3]
    except Exception:
        indices = list(range(min(3, len(state.get("snippets", [])))))

    return {**state, "selected": indices}


# =========================
# Generate (final answer)
# =========================
def generate(state: AgentState) -> AgentState:
    llm = build_llm(temp=0.2)

    snippets = state.get("snippets", [])
    selected = state.get("selected", list(range(min(3, len(snippets)))))
    chosen = [snippets[i] for i in selected]

    context_block = render_context([
        {"source": c["source"], "lines": c["lines"], "content": c["content"]} for c in chosen
    ])
    user_prompt = build_user_prompt(state.get("question", ""), context_block)

    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template("{user_input}")
    ])
    chain = prompt | llm
    resp = chain.invoke({"user_input": user_prompt})
    answer_text = getattr(resp, "content", "").strip()

    # pack sources
    def _unique_sources(snips: List[Dict[str, Any]]):
        uniq = {(s["source"], tuple(s["lines"])): s for s in snips}
        return [{"name": k[0], "lines": list(k[1]), "chunk_id": v.get("chunk_id")} for k, v in uniq.items()]

    followups = [
        "What documentation should I provide for an accommodation request?",
        "What are interim accommodations if there are delays?",
        "How do dispute resolution processes work at my institution?",
    ]

    return {**state, "answer": answer_text, "sources": _unique_sources(chosen), "followUps": followups}


# =========================
# Memory (rolling summary)
# =========================
def memory(state: AgentState) -> AgentState:
    prev = state.get("summary", "").strip()
    q = state.get("question", "").strip()
    a = state.get("answer", "").strip()

    llm = build_llm(
        model_env_var="SUMMARY_MODEL",
        default_model=os.getenv("LLM_MODEL", "gemini-1.5-flash"),
        temp=0.2,
    )

    template = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(
            "You are a concise conversation summarizer. Keep key entities and user goals. "
            "Limit to 3-4 short bullet points. No citations. No sensitive data."
        ),
        HumanMessagePromptTemplate.from_template(
            "Previous summary:\n{prev}\n\nNew exchange:\nUser: {q}\nAssistant: {a}\n\nUpdate the summary:"
        ),
    ])
    chain = template | llm
    resp = chain.invoke({"prev": prev, "q": q, "a": a})
    new_summary = getattr(resp, "content", prev).strip()
    return {**state, "summary": new_summary}


# =========================
# Fallback chat (no retrieval)
# =========================
def fallback_chat(state: AgentState) -> AgentState:
    llm = build_llm()
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(
            "You are a brief, friendly assistant. If user asks about policy, suggest rephrasing their query."
        ),
        HumanMessagePromptTemplate.from_template("{q}")
    ])
    chain = prompt | llm
    resp = chain.invoke({"q": state.get("question", "")})
    txt = getattr(resp, "content", "").strip()
    return {**state, "answer": txt, "sources": [], "followUps": []}


# =========================
# Build & compile the graph
# =========================
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router)
    graph.add_node("retrieve", retrieve)
    graph.add_node("reason", reason)
    graph.add_node("generate", generate)
    graph.add_node("memory", memory)
    graph.add_node("fallback_chat", fallback_chat)

    graph.add_edge(START, "router")

    graph.add_conditional_edges(
        "router",
        route_edge,  # MUST return one of the keys below
        {
            "policy_lookup": "retrieve",
            "fallback_chat": "fallback_chat",
        },
    )

    graph.add_edge("retrieve", "reason")
    graph.add_edge("reason", "generate")
    graph.add_edge("generate", "memory")
    graph.add_edge("memory", END)

    graph.add_edge("fallback_chat", END)

    # checkpointing with in-memory store; thread_id=session_id
    memory_saver = MemorySaver()
    return graph.compile(checkpointer=memory_saver)


# =========================
# Public entrypoint
# =========================
def run_agent(question: str, session_id: str = "default") -> Dict[str, Any]:
    app = build_graph()
    config = {"configurable": {"thread_id": session_id}}
    result = app.invoke({"question": question, "session_id": session_id}, config=config)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "followUps": result.get("followUps", []),
        "summary": result.get("summary", ""),
        "session_id": session_id,
    }


# =========================
# Local test
# =========================
if __name__ == "__main__":
    out = run_agent("What is the definition of disability under the Code?", session_id="demo-1")
    print(out["answer"])
    print("\nSources:", out["sources"])
    print("\nFollow-ups:", out["followUps"])
    print("\nSummary:", out["summary"])
