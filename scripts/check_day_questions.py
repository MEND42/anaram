"""Ask about random days in different wordings and check that every source belongs to the day or to the labelled nearby days."""
import datetime as dt
import os
import random
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
os.environ.setdefault("ANARAM_BASE_URL", "http://127.0.0.1:8084/v1")
os.environ.setdefault("ANARAM_MODEL", "gemma-4-26b")
from anaram.graph import _fa_day, build_anaram_graph  # noqa: E402

g, rnd, bad, secs, kinds = build_anaram_graph(), random.Random(7), 0, [], {}
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 40):
    d = dt.date(2014, 1, 1) + dt.timedelta(days=rnd.randrange(4730))
    iso = d.isoformat()
    q = [f"در تاریخ {_fa_day(iso)} چه اتفاق مهمی در افغانستان رخ داد؟", f"what was the most important news on {d.day}.{d.month}.{d.year}", f"چه اتفاقی در {_fa_day(iso, True)} رخ داد؟",
         f"What happened in Afghanistan on {d:%B} {d.day}, {d.year}?", f"{d.day}/{d.month}/{d.year} چه خبر بود؟"][i % 5]
    t = time.time()
    o = g.invoke({"question": q, "mode": "research", "top_k": 5, "retrieval_attempts": 0, "trace": []})
    secs.append(time.time() - t)
    top, _, near = o["answer"].partition("در روزهای نزدیک")
    dates = [c["date_gregorian"][:10] for c in o["citations"]]
    used = lambda s: {int(x.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))) for x in re.findall(r"\[([\d۰-۹]+)\]", s)}
    why = []
    if o.get("abstained") or not dates:
        why.append("no answer")
    if any(n > len(dates) for n in used(o["answer"])):
        why.append("source number without a source")
    elif [n for n in used(top) if dates[n - 1] != iso]:
        why.append("news of another day shown as this day's")
    elif [n for n in used(near) if not 0 < abs((dt.date.fromisoformat(dates[n - 1]) - d).days) <= 7]:
        why.append("nearby news too far away")
    k = "empty day" if "خبری" in top[:60] and near else "thin day" if near else "normal day"
    kinds[k] = kinds.get(k, 0) + 1
    bad += bool(why)
    print("BAD" if why else "ok ", iso, k, f"{secs[-1]:.1f}s", "; ".join(why), "|", q if why else "")
print(f"\n{len(secs) - bad}/{len(secs)} right, {kinds}, median {sorted(secs)[len(secs) // 2]:.1f}s, slowest {max(secs):.1f}s")
