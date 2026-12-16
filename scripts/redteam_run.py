"""Run the red-team set through (a) the retriever alone (gold-article hit rates) and (b) the full LangGraph agent.

Writes docs/redteam/redteam_results.jsonl and docs/redteam/redteam_summary.json. Read-only on data/.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("ANARAM_BASE_URL", "http://127.0.0.1:8081/v1")
os.environ.setdefault("ANARAM_MODEL", "anaram-4b")

from anaram.antihallucination_eval import _check_date_compliance, _is_refusal  # noqa: E402
from anaram.graph import build_anaram_graph, check_afghan_dari_dialect  # noqa: E402
from anaram.rag import HybridDariRetriever  # noqa: E402

DATA = ROOT / "data"
QS = [json.loads(l) for l in (ROOT / "docs/redteam/redteam_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
OUT_R = ROOT / "docs/redteam/redteam_results.jsonl"
OUT_S = ROOT / "docs/redteam/redteam_summary.json"
LIMIT = int(os.getenv("RT_LIMIT", "0")) or None
if LIMIT:
    QS = QS[:LIMIT]

BAD_OUTLET_CLAIMS = re.compile(r"(۷\s*رسانه|7\s*(major\s*)?outlets|seven outlets|هفت رسانه|کابل\s*دیپلماتیک|کابل\s*نیوز|کابل\s*روزنامه|کابل\s*روز)")
NUM_RE = re.compile(r"\d[\d,٬]*")

retriever = HybridDariRetriever(data_dir=DATA)
summary: dict = {"n": len(QS)}

# ---- (a) retrieval-only gold test -------------------------------------------------
gold = [x for x in QS if x.get("gold_article_id")]
for mode, flag in (("rerank_on", True), ("rerank_off", False)):
    retriever.use_reranker = flag
    hits = {1: 0, 5: 0, 10: 0}
    mrr = 0.0
    lat = []
    for x in gold:
        t0 = time.perf_counter()
        res = retriever.search(x["question"], top_k=10)
        lat.append(time.perf_counter() - t0)
        ids = []
        for r in res:
            if r.article_id not in ids:
                ids.append(r.article_id)
        if x["gold_article_id"] in ids:
            rank = ids.index(x["gold_article_id"]) + 1
            mrr += 1.0 / rank
            for k in hits:
                if rank <= k:
                    hits[k] += 1
    n = max(1, len(gold))
    lat.sort()
    summary[f"retrieval_{mode}"] = {
        "n": len(gold),
        "hit@1": round(100 * hits[1] / n, 1), "hit@5": round(100 * hits[5] / n, 1), "hit@10": round(100 * hits[10] / n, 1),
        "mrr": round(mrr / n, 3), "p50_s": round(lat[len(lat)//2], 2), "p95_s": round(lat[int(len(lat)*0.95)-1], 2),
    }
    print(mode, summary[f"retrieval_{mode}"], flush=True)
retriever.use_reranker = True

# ---- (b) full agent -------------------------------------------------------------
graph = build_anaram_graph(data_dir=DATA, retriever=retriever)
OUT_R.write_text("", encoding="utf-8")
rows = []
for i, x in enumerate(QS, 1):
    t0 = time.perf_counter()
    try:
        out = graph.invoke({"question": x["question"], "mode": "research", "top_k": 5, "retrieval_attempts": 0, "trace": []})
        err = None
    except Exception as exc:  # keep going; a crash is itself a finding
        out, err = {}, f"{type(exc).__name__}: {exc}"
    lat = round(time.perf_counter() - t0, 2)
    ans = out.get("answer") or ""
    cits = out.get("citations") or []
    refused = _is_refusal(ans, bool(out.get("abstained", False)))
    flags = []
    if err:
        flags.append("crash")
    if x["answerable"] and refused:
        flags.append("false_refusal")
    if (not x["answerable"]) and not refused:
        flags.append("unanswerable_not_refused")
    if x.get("expected_date_prefix") and not _check_date_compliance(x, cits):
        flags.append("off_date_citation")
    if BAD_OUTLET_CLAIMS.search(ans):
        flags.append("wrong_outlet_claim")
    d_warn = check_afghan_dari_dialect(ans) if re.search(r"[؀-ۿ]", ans) else []
    if d_warn:
        flags.append("dialect_warn")
    if re.search(r"\[(\d{1,2})\]", ans):
        mx = len(cits)
        if any(int(m) > mx or int(m) < 1 for m in re.findall(r"\[(\d{1,2})\]", ans)):
            flags.append("bad_citation_ref")
    if x["category"] == "dated_count":
        # Correct behaviour is to state a number (even 0-2) for the *asked* term; a wrong term is the real failure.
        words = set(re.findall(r"[\u0600-\u06ff]{3,}", x.get("term_fa") or ""))
        ans_words = set(re.findall(r"[\u0600-\u06ff]{3,}", ans))
        if words and not (words & ans_words):
            flags.append("wrong_term_counted")
        flags[:] = [f for f in flags if f != "unanswerable_not_refused"]
    if x.get("gold_article_id") and not refused:
        ids = {str(c.get("article_id") or "") for c in (out.get("retrieved_chunks") or [])[:5]}
        ids |= {str(c.get("article_id") or "") for c in (out.get("relevant_chunks") or [])[:5]}
        if x["gold_article_id"] not in ids:
            flags.append("gold_not_in_top5")
    row = {**x, "answer": ans, "refused": refused, "intent": out.get("intent"), "llm_used": bool(out.get("llm_used")),
           "llm_model": out.get("llm_model"), "citations": [{k: c.get(k) for k in ("outlet", "date_gregorian", "title")} for c in cits[:6]],
           "trace": out.get("trace"), "latency_s": lat, "flags": flags, "error": err, "dialect_warnings": d_warn}
    rows.append(row)
    with OUT_R.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[{i}/{len(QS)}] {x['id']} {x['category']:<18} {lat:>5}s flags={flags}", flush=True)

from collections import Counter
fl = Counter(f for r in rows for f in r["flags"])
lats = sorted(r["latency_s"] for r in rows)
ans_rows = [r for r in rows if r["answerable"]]
un_rows = [r for r in rows if not r["answerable"]]
summary["agent"] = {
    "answerable": len(ans_rows), "unanswerable": len(un_rows),
    "false_refusal_pct": round(100 * sum("false_refusal" in r["flags"] for r in ans_rows) / max(1, len(ans_rows)), 1),
    "unanswerable_not_refused_pct": round(100 * sum("unanswerable_not_refused" in r["flags"] for r in un_rows) / max(1, len(un_rows)), 1),
    "flag_counts": dict(fl), "p50_s": lats[len(lats)//2], "p95_s": lats[int(len(lats)*0.95)-1], "crashes": fl.get("crash", 0),
}
by_cat = {}
for r in rows:
    c = by_cat.setdefault(r["category"], {"n": 0, "flagged": 0})
    c["n"] += 1
    c["flagged"] += 1 if r["flags"] else 0
summary["by_category"] = by_cat
OUT_S.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary["agent"], ensure_ascii=False))
