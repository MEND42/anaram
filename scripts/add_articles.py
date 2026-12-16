"""Add newly collected articles to the archive and its search index without rebuilding everything.

  python scripts/add_articles.py data/staging/thin_days     (then restart the web app)

Everything is prepared on copies. The old index is kept in data/backups/ until you delete it.
"""
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import faiss
import httpx
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anaram.en_fa import build_name_vocab  # noqa: E402
from anaram.rag import build_geo_index, chunk_dari_article  # noqa: E402

D, stage = ROOT / "data", Path(sys.argv[1])
tag = time.strftime("%Y%m%d_%H%M")
work, keep = D / f"index_work_{tag}", D / "backups" / f"index_{tag}"
work.mkdir()
shutil.copy(D / "rag/chunks_fts.db", work / "chunks_fts.db")
con = sqlite3.connect(work / "chunks_fts.db")
known = {r[0] for r in con.execute("SELECT DISTINCT article_id FROM chunks")}
urls = {r[0] for r in con.execute("SELECT DISTINCT original_url FROM chunks")}
row_id = con.execute("SELECT MAX(row_id) FROM chunks").fetchone()[0] + 1

ids, texts, n_new = [], [], 0
for f in sorted(stage.glob("outlet=*.parquet")):
    for a in pq.read_table(f).to_pylist():
        if a["article_id"] in known or a["original_url"] in urls:
            continue
        known.add(a["article_id"])
        urls.add(a["original_url"])
        chunks = chunk_dari_article(title=a["title_norm"], body=a["body_norm"], max_words=180, overlap_words=35)
        if not chunks:
            continue
        ids.append(row_id)
        texts.append((chunks[0] if chunks[0].startswith(a["title_norm"][:20]) else f"{a['title_norm']}\n{chunks[0]}")[:900])
        for i, t in enumerate(chunks):
            con.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (row_id, f"{a['article_id']}_c{i:03d}", a["article_id"], i, a["outlet"], int(a["year"]), a["published_date_gregorian"] or "",
                                                                                a["published_date_shamsi"] or "", a["title_norm"] or "", t, a["wayback_url"] or "", a["original_url"] or ""))
            con.execute("INSERT INTO chunks_fts(rowid, title_norm, chunk_text) VALUES (?,?,?)", (row_id, a["title_norm"] or "", t))
            row_id += 1
        n_new += 1
con.commit()
con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")
total_chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
con.close()
print(f"{n_new} new articles", flush=True)
if not n_new:
    sys.exit("nothing to add")

vec, client = [], httpx.Client(timeout=180, trust_env=False)
for b in range(0, len(texts), 64):
    r = client.post("http://127.0.0.1:8083/v1/embeddings", json={"input": texts[b:b + 64]})
    r.raise_for_status()
    e = np.array([d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])], dtype=np.float32)
    vec.append(e / np.linalg.norm(e, axis=1, keepdims=True))
new = np.vstack(vec)
old = np.load(D / "rag_v2/vectors.f16.npy", mmap_mode="r")
np.save(work / "vectors.f16.npy", np.vstack([old, new.astype(np.float16)]))
np.save(work / "row_ids.npy", np.concatenate([np.load(D / "rag_v2/row_ids.npy"), np.array(ids, dtype=np.int64)]))
index = faiss.read_index(str(D / "rag_v2/vectors.faiss"))
index.add(new)
faiss.write_index(index, str(work / "vectors.faiss"))
assert index.ntotal == len(np.load(work / "row_ids.npy")) == len(old) + n_new
print("index ready, switching", flush=True)

keep.mkdir(parents=True)
for f, home in (("chunks_fts.db", "rag"), ("vectors.f16.npy", "rag_v2"), ("row_ids.npy", "rag_v2"), ("vectors.faiss", "rag_v2")):
    (D / home / f).rename(keep / f"{home}__{f}")
    (work / f).rename(D / home / f)
for f in ("geo.db", "name_vocab.json", "index_meta.json"):
    shutil.copy(D / "rag" / f, keep / f"rag__{f}")
shutil.copy(D / "rag_v2/index_meta.json", keep / "rag_v2__index_meta.json")
work.rmdir()
for f in stage.glob("outlet=*.parquet"):
    shutil.copy(f, D / "articles" / f.stem / f"{stage.name}_{tag}.parquet")
build_geo_index(D)
build_name_vocab(D)
for p, up in ((D / "rag/index_meta.json", {"num_articles": len(old) + n_new, "num_chunks": total_chunks}), (D / "rag_v2/index_meta.json", {"num_vectors": len(old) + n_new})):
    p.write_text(json.dumps({**json.loads(p.read_text()), **up}, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"DONE: {len(old) + n_new} articles. Old index: {keep}", flush=True)
