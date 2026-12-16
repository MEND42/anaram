"""Build data/rag_v2: bge-m3 vectors computed on the local GPU server (port 8083). Resumable; never touches data/rag.

  python scripts/build_rag_v2.py            # first passage of every article (title + lead)
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "rag_v2"
URL = "http://127.0.0.1:8083/v1/embeddings"
DIM, BATCH = 1024, 64


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{ROOT / 'data/rag/chunks_fts.db'}?mode=ro", uri=True)
    rows = con.execute("SELECT MIN(row_id), title_norm, chunk_text FROM chunks GROUP BY article_id ORDER BY 1").fetchall()
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    texts = [(r[2] if r[2].startswith(r[1][:20]) else f"{r[1]}\n{r[2]}")[:900] for r in rows]
    np.save(OUT / "row_ids.npy", ids)
    n = len(texts)
    mm_path, done_path = OUT / "vectors.f16.npy", OUT / "done.json"
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    vec = np.lib.format.open_memmap(mm_path, mode="r+" if done else "w+", dtype=np.float16, shape=(n, DIM))
    client = httpx.Client(timeout=180, trust_env=False)
    todo = [b for b in range(0, n, BATCH) if b not in done]
    t0 = time.time()

    def work(b: int) -> int:
        for attempt in range(4):
            try:
                r = client.post(URL, json={"input": texts[b:b + BATCH]})
                r.raise_for_status()
                e = np.array([d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])], dtype=np.float32)
                vec[b:b + len(e)] = e / np.linalg.norm(e, axis=1, keepdims=True)
                return b
            except Exception as exc:
                err = exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"batch {b}: {err}")

    with ThreadPoolExecutor(3) as ex:
        for k, b in enumerate(ex.map(work, todo), 1):
            done.add(b)
            if k % 100 == 0 or k == len(todo):
                vec.flush()
                done_path.write_text(json.dumps(sorted(done)))
                rate = k * BATCH / (time.time() - t0)
                print(f"{len(done) * BATCH}/{n} {rate:.0f}/s eta {(len(todo) - k) * BATCH / rate / 60:.0f} min", flush=True)
    import faiss

    index = faiss.IndexFlatIP(DIM)
    for i in range(0, n, 20000):
        index.add(np.asarray(vec[i:i + 20000], dtype=np.float32))
    faiss.write_index(index, str(OUT / "vectors.faiss"))
    (OUT / "index_meta.json").write_text(json.dumps({"model_name": "bge-m3 (Q8_0, llama-server)", "unit": "first passage per article", "num_vectors": n, "embedding_dim": DIM}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
