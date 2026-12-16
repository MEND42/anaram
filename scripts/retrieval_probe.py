"""Hit rates of the right article on the gold questions, by language. Usage: retrieval_probe.py [dev|test]"""
import json, re, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from anaram.rag import HybridDariRetriever
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
r = HybridDariRetriever(data_dir=ROOT / "data")
qs = [json.loads(l) for l in (ROOT / "evalset/questions.jsonl").read_text().splitlines()]
res, lat = {}, []
for q in [q for q in qs if q["category"] == "gold" and q["split"] == split]:
    lang = "fa" if re.search(r"[؀-ۿ]", q["question"]) else "en"
    t = time.perf_counter(); hits = r.search(q["question"], top_k=40); lat.append(time.perf_counter() - t)
    ids = [h.article_id for h in hits]; g = q["gold_article_id"]
    res.setdefault(lang, []).append((ids.index(g) + 1 if g in ids else None, hits[0].rerank_score if hits else None, q["question"][:70], q["gold_title"][:60]))
for lang, v in res.items():
    n = len(v); h = lambda k: round(100 * sum(x[0] is not None and x[0] <= k for x in v) / n)
    print(f"{lang}: n={n} hit@1={h(1)} hit@5={h(5)} in pool={h(40)}")
    for x in v:
        if x[0] is None or x[0] > 5: print("   miss", x)
lat.sort(); print("search p50 %.2fs p95 %.2fs" % (lat[len(lat)//2], lat[int(.95*(len(lat)-1))]))
