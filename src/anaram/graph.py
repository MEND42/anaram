from __future__ import annotations

import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from anaram.config import DEFAULT_DATA_DIR
from anaram.finetune_prep import AFGHAN_DARI_STYLE_SYSTEM_PROMPT
from anaram.normalize import normalize_dari
from anaram.rag import HybridDariRetriever

logger = logging.getLogger(__name__)

# Iranian Persian terms that should be avoided in favor of authentic Afghan Dari equivalents
IRANIAN_TO_AFGHAN_DARI_MAP = {
    "فروردین": "حمل",
    "اردیبهشت": "ثور",
    "خرداد": "جوزا",
    "شهریور": "سنبله",
    "آبان": "عقرب",
    "آذر": "قوس",
    "بهمن": "دلو",
    "اسفند": "حوت",
    "دانشگاه": "پوهنتون",
    "دانشجو": "محصل",
    "خیابان": "سرک",
    "استان": "ولایت",
    "شهرستان": "ولسوالی",
    "شهردار": "شاروال",
    "یارانه": "سبسایدی",
    "ماشین": "موتر",
}

# Lightweight Afghan Dari query expansion synonyms for Corrective RAG rewrites
AFGHAN_QUERY_EXPANSIONS = {
    "دانشگاه": "پوهنتون",
    "پوهنتون": "دانشگاه",
    "استان": "ولایت",
    "ولایت": "استان",
    "قندهار": "کندهار",
    "کندهار": "قندهار",
    "قندوز": "کندز",
    "کندز": "قندوز",
    "انفجار": "حمله انتحاری بمب ماین",
    "صلح": "مذاکرات توافق آتش‌بس",
    "اقتصاد": "تجارت بازار افغانی بانک",
    "انتخابات": "کمیسیون انتخابات رای‌دهی نامزد",
}


class AnaramState(TypedDict):
    question: str
    search_query: str
    outlet_filter: Optional[str]
    year_filter: Optional[int]
    top_k: int
    retrieval_attempts: int
    retrieved_chunks: List[Dict[str, Any]]
    relevant_chunks: List[Dict[str, Any]]
    answer: str
    citations: List[Dict[str, str]]
    dialect_warnings: List[str]
    dialect_passed: bool


def check_afghan_dari_dialect(text: str) -> List[str]:
    """Detect Iranian-Persian lexical drift in generated output."""
    norm = normalize_dari(text)
    warnings: List[str] = []
    for ir_term, af_term in IRANIAN_TO_AFGHAN_DARI_MAP.items():
        if re.search(rf"(?<!\w){re.escape(ir_term)}(?!\w)", norm):
            warnings.append(f"'{ir_term}' -> prefer Afghan Dari '{af_term}'")
    return warnings


def _call_openai_compatible_llm(
    system_prompt: str,
    user_prompt: str,
) -> Optional[str]:
    """Call any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, or fine-tuned Anaram LoRA)."""
    api_key = os.getenv("ANARAM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ANARAM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("ANARAM_MODEL") or "gpt-4o-mini"

    if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        return None

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        logger.warning("LLM call failed (%s); falling back to extractive Dari synthesis.", exc)
        return None


def _extractive_dari_synthesis(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Zero-API-key grounded fallback synthesizer for offline testing and demos."""
    if not chunks:
        return f"برای پرسش «{question}» در آرشیف فعلی انارم سند مرتبطی یافت نشد."

    lines = [f"بر اساس آرشیف رسانه‌های فارسی دری افغانستان در انارم، نکات مرتبط با «{question}» چنین است:"]
    for i, c in enumerate(chunks[:4], start=1):
        snippet = c["chunk_text"].replace("\n", " ")[:280].strip()
        date_label = c["published_date_shamsi"] or c["published_date_gregorian"] or str(c["year"])
        lines.append(f"{i}. [{c['outlet']} | {date_label}] {c['title_norm']}: {snippet}...")
    return "\n".join(lines)


def build_anaram_graph(data_dir: Path = DEFAULT_DATA_DIR):
    """Compile the LangGraph Corrective & Dialect-Aware Afghan Dari RAG workflow."""
    retriever = HybridDariRetriever(data_dir=data_dir)

    def retrieve_node(state: AnaramState) -> Dict[str, Any]:
        query = state.get("search_query") or state["question"]
        results = retriever.search(
            query=query,
            top_k=state.get("top_k", 5),
            outlet=state.get("outlet_filter"),
            year=state.get("year_filter"),
        )
        return {
            "retrieved_chunks": [r.to_dict() for r in results],
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
        }

    def grade_documents_node(state: AnaramState) -> Dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        # Keep chunks passing minimum semantic similarity or strong BM25 match
        relevant = [
            c for c in chunks if c["dense_score"] >= 0.72 or c["bm25_score"] >= 1.5
        ]
        # Always retain top-2 if everything was slightly below threshold on final attempt
        if not relevant and state.get("retrieval_attempts", 0) >= 2:
            relevant = chunks[:2]
        return {"relevant_chunks": relevant}

    def should_rewrite(state: AnaramState) -> str:
        if len(state.get("relevant_chunks", [])) >= 2:
            return "generate"
        if state.get("retrieval_attempts", 0) < 2:
            return "rewrite"
        return "generate"

    def rewrite_query_node(state: AnaramState) -> Dict[str, Any]:
        q = normalize_dari(state["question"])
        expansions: List[str] = []
        for term, extra in AFGHAN_QUERY_EXPANSIONS.items():
            if term in q:
                expansions.append(extra)
        rewritten = f"{q} {' '.join(expansions)}".strip() if expansions else f"{q} افغانستان"
        return {"search_query": rewritten}

    def generate_node(state: AnaramState) -> Dict[str, Any]:
        chunks = state.get("relevant_chunks") or state.get("retrieved_chunks", [])[:3]
        citations = [
            {
                "outlet": c["outlet"],
                "date_gregorian": c["published_date_gregorian"],
                "date_shamsi": c["published_date_shamsi"],
                "title": c["title_norm"],
                "wayback_url": c["wayback_url"],
            }
            for c in chunks
        ]

        context_blocks = []
        for idx, c in enumerate(chunks, start=1):
            context_blocks.append(
                f"[سند {idx} | منبع: {c['outlet']} | تاریخ: {c['published_date_gregorian']} / {c['published_date_shamsi']}]\n"
                f"{c['chunk_text']}\n"
                f"لینک آرشیف: {c['wayback_url']}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)
        user_prompt = (
            f"پرسش کاربر: {state['question']}\n\n"
            f"اسناد بازیابی‌شده از آرشیف رسانه‌های افغانستان:\n{context_str}\n\n"
            "فقط بر اساس اسناد بالا و با زبان معیاری فارسی دری افغانستان پاسخ دهید و منابع را ذکر کنید."
        )

        llm_answer = _call_openai_compatible_llm(AFGHAN_DARI_STYLE_SYSTEM_PROMPT, user_prompt)
        answer = llm_answer or _extractive_dari_synthesis(state["question"], chunks)
        return {"answer": answer, "citations": citations}

    def dialect_critic_node(state: AnaramState) -> Dict[str, Any]:
        warnings = check_afghan_dari_dialect(state.get("answer", ""))
        return {
            "dialect_warnings": warnings,
            "dialect_passed": len(warnings) == 0,
        }

    builder = StateGraph(AnaramState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("generate", generate_node)
    builder.add_node("dialect_critic", dialect_critic_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        should_rewrite,
        {
            "rewrite": "rewrite_query",
            "generate": "generate",
        },
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate", "dialect_critic")
    builder.add_edge("dialect_critic", END)

    return builder.compile()
