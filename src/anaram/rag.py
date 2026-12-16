from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import datetime as dt
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple, Sequence

import duckdb
import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.config import DEFAULT_DATA_DIR
from anaram.normalize import normalize_dari
from anaram.en_fa import get_name_index
from anaram.query_parser import _FA_STOP, AFGHAN_SCOPE_REGEX, translate_query_to_afghan_persian

logger = logging.getLogger(__name__)

# Strong multilingual Persian/Afghan Persian embedding model (1024-dim, supported natively by fastembed)
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
DEFAULT_RERANKER_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
_RERANKER_CACHE: Dict[str, Any] = {}


_EVENT_HEADLINE = re.compile(
    r"کشته|زخمی|جان باخت|انفجار|حمله|درگیری|بازداشت|ربوده|اعدام|شلاق|زلزله|زمین‌لرزه|سیلاب|سقوط|تصرف|آتش‌سوزی|اخراج|ممنوع|فرمان|قانون|توافق|امضا|انتخابات|رای|استعفا|برکنار|تعیین|گماشت|سفر|دیدار|نشست|اعلام|تحریم|کمک|افتتاح|آغاز|بسته شد|تظاهرات|اعتراض")
_OPINION_HEADLINE = re.compile(r"طنز|یادداشت|نقد|تحلیل|چیست\s*[؟?]?$|چرا |چگونه|شعر|داستان|کتاب|فلسف|نگاهی|روایت|قسمت|بخش (اول|دوم|سوم|چهارم|پنجم)|؟$")
RERANK_POOL = int(os.getenv("ANARAM_RERANK_POOL", "40"))
RERANK_URL = os.getenv("ANARAM_RERANK_URL", "http://127.0.0.1:8082")
_gpu_client: Optional[Any] = None
_gpu_down_until = 0.0


def gpu_rerank(query: str, docs: List[str]) -> Optional[List[float]]:
    """Score documents with bge-reranker-v2-m3 on the local GPU server. None when it is not running (retry after 30 s)."""
    global _gpu_client, _gpu_down_until
    if not RERANK_URL or time.monotonic() < _gpu_down_until:
        return None
    try:
        if _gpu_client is None:
            import httpx

            _gpu_client = httpx.Client(timeout=20.0, trust_env=False)
        res = _gpu_client.post(f"{RERANK_URL}/v1/rerank", json={"query": query, "documents": docs})
        res.raise_for_status()
        out = [0.0] * len(docs)
        for x in res.json()["results"]:
            out[int(x["index"])] = float(x["relevance_score"])
        return out
    except Exception as exc:
        logger.warning("GPU reranker unavailable (%s); using the CPU reranker.", exc)
        _gpu_down_until = time.monotonic() + 30
        return None


EMBED_URL = os.getenv("ANARAM_EMBED_URL", "http://127.0.0.1:8083")
_embed_down_until = 0.0


@lru_cache(maxsize=4096)
def _gpu_embed_cached(text: str) -> bytes:
    global _gpu_client
    if _gpu_client is None:
        import httpx

        _gpu_client = httpx.Client(timeout=20.0, trust_env=False)
    res = _gpu_client.post(f"{EMBED_URL}/v1/embeddings", json={"input": [text]})
    res.raise_for_status()
    v = np.array(res.json()["data"][0]["embedding"], dtype=np.float32)
    return (v / (np.linalg.norm(v) + 1e-12)).tobytes()


def gpu_embed(text: str) -> Optional[np.ndarray]:
    """bge-m3 query vector from the local GPU server, or None when it is not running."""
    global _embed_down_until
    if not EMBED_URL or time.monotonic() < _embed_down_until:
        return None
    try:
        return np.frombuffer(_gpu_embed_cached(text), dtype=np.float32).reshape(1, -1)
    except Exception as exc:
        logger.warning("GPU embedder unavailable (%s); using the MiniLM index.", exc)
        _embed_down_until = time.monotonic() + 30
        return None


def build_geo_index(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Which archived article mentions which province (whole words, all spellings) -> data/rag/geo.db"""
    from anaram.analytics import AFGHAN_PROVINCES, _dedup_articles_sql
    from anaram.query_parser import _PROVINCE_PATTERNS

    names = {en: fa for en, fa, _ in _PROVINCE_PATTERNS}
    fix = {"Daykundi": "Daikundi", "Jawzjan": "Jowzjan"}
    con = duckdb.connect()
    con.execute(f"CREATE TABLE a AS SELECT article_id, title_norm || ' ' || body_norm AS t FROM ({_dedup_articles_sql(data_dir)})")
    out = data_dir / "rag" / "geo.db"
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("CREATE TABLE article_province (province TEXT, article_id TEXT, PRIMARY KEY (province, article_id)) WITHOUT ROWID")
    for en, _, pat in AFGHAN_PROVINCES:
        fa = names[fix.get(en, en)]
        rows = con.execute("SELECT article_id FROM a WHERE regexp_matches(t, ?)", [pat]).fetchall()
        db.executemany("INSERT OR IGNORE INTO article_province VALUES (?, ?)", [(fa, x[0]) for x in rows])
    db.commit()
    db.close()
    tmp.replace(out)
    return out


def get_multilingual_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> Optional[Any]:
    """Lazily load and cache the ONNX multilingual cross-encoder reranker (100+ languages incl. Persian/English)."""
    if os.getenv("ANARAM_DISABLE_RERANKER", "false").strip().lower() == "true":
        return None
    if model_name in _RERANKER_CACHE:
        return _RERANKER_CACHE[model_name]
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        rr = TextCrossEncoder(model_name=model_name)
        _RERANKER_CACHE[model_name] = rr
        logger.info("Loaded multilingual ONNX cross-encoder reranker: %s", model_name)
        return rr
    except Exception as exc:
        logger.warning("Multilingual reranker unavailable (%s); continuing with RRF fusion only.", exc)
        return None

CHUNK_SCHEMA = pa.schema(
    [
        ("chunk_id", pa.string()),
        ("article_id", pa.string()),
        ("chunk_index", pa.int32()),
        ("outlet", pa.string()),
        ("year", pa.int32()),
        ("published_date_gregorian", pa.string()),
        ("published_date_shamsi", pa.string()),
        ("title_norm", pa.string()),
        ("chunk_text", pa.string()),
        ("wayback_url", pa.string()),
        ("original_url", pa.string()),
    ]
)


@dataclass
class RetrievedChunk:
    chunk_id: str
    article_id: str
    outlet: str
    year: int
    published_date_gregorian: str
    published_date_shamsi: str
    title_norm: str
    chunk_text: str
    wayback_url: str
    score: float
    dense_score: float
    bm25_score: float
    rerank_score: Optional[float] = None
    dense_backend: str = "none"
    rerank_backend: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def tokenize_dari(text: str) -> List[str]:
    """Tokenize normalized Afghan Persian text preserving ZWNJ inside words."""
    norm = normalize_dari(text)
    return re.findall(r"[\u0600-\u06ff\u200cA-Za-z0-9]+", norm)


def chunk_dari_article(
    title: str,
    body: str,
    max_words: int = 180,
    overlap_words: int = 35,
) -> List[str]:
    """Split an Afghan Persian article into overlapping paragraph/word-aware chunks prefixed with title."""
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    words_stream: List[str] = []
    for p in paragraphs:
        words_stream.extend(p.split())

    if not words_stream:
        return []

    chunks: List[str] = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words_stream), step):
        piece = " ".join(words_stream[start : start + max_words]).strip()
        if len(piece.split()) < 20 and chunks:
            chunks[-1] = f"{chunks[-1]} {piece}".strip()
            break
        prefix = f"{title}\n" if title else ""
        chunks.append(f"{prefix}{piece}".strip())
        if start + max_words >= len(words_stream):
            break
    return chunks


class DariEmbedder:
    """Wrapper around fastembed multilingual ONNX models (defaults to intfloat/multilingual-e5-large)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._use_e5_prefix = "e5" in model_name.lower()
        self._model = TextEmbedding(model_name=model_name, threads=max(4, min(12, os.cpu_count() or 8)))

    def embed_passages(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        inputs = [f"passage: {t}" for t in texts] if self._use_e5_prefix else texts
        total = len(inputs)
        if total >= 4000 and (os.cpu_count() or 1) >= 8:
            from concurrent.futures import ThreadPoolExecutor
            from fastembed import TextEmbedding

            n_workers = min(8, max(2, (os.cpu_count() or 8) // 2))
            logger.info("Using %d parallel ONNX embedding workers for %d chunks...", n_workers, total)
            models = [TextEmbedding(model_name=self.model_name, threads=2) for _ in range(n_workers)]
            shard_size = (total + n_workers - 1) // n_workers
            shards = [inputs[i : i + shard_size] for i in range(0, total, shard_size)]

            def _embed_shard(pair: Tuple[int, Any, List[str]]) -> np.ndarray:
                w_idx, m, shard = pair
                out_list: List[np.ndarray] = []
                for idx, v in enumerate(m.embed(shard, batch_size=batch_size), start=1):
                    out_list.append(v)
                    if idx % 10000 == 0 or idx == len(shard):
                        logger.info("[worker %d] Embedded %d / %d shard chunks", w_idx, idx, len(shard))
                return np.asarray(out_list, dtype=np.float32)

            with ThreadPoolExecutor(max_workers=len(shards)) as ex:
                parts = list(ex.map(_embed_shard, [(i, models[i], shards[i]) for i in range(len(shards))]))
            arr = np.vstack(parts).astype(np.float32)
        else:
            vecs: List[np.ndarray] = []
            for i, vec in enumerate(self._model.embed(inputs, batch_size=batch_size), start=1):
                vecs.append(vec)
                if i % 5000 == 0 or i == total:
                    logger.info("Embedded %d / %d chunks (%.1f%%)", i, total, 100.0 * i / total)
            arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return np.ascontiguousarray(arr / norms, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        norm_q = normalize_dari(query)
        q_in = f"query: {norm_q}" if self._use_e5_prefix else norm_q
        vec = list(self._model.embed([q_in]))[0]
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr)) + 1e-12
        return np.ascontiguousarray(arr / norm, dtype=np.float32)


def _write_faiss_index(vectors: np.ndarray, faiss_path: Path) -> str:
    """Build and persist a FAISS vector index (HNSW for large corpora, FlatIP for small corpora)."""
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)
    n, dim = vecs.shape
    if n >= 256:
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 128
        index.hnsw.efSearch = 64
        index_type = "HNSWFlat(M=32,IP)"
    else:
        index = faiss.IndexFlatIP(dim)
        index_type = "FlatIP"
    index.add(vecs)
    faiss.write_index(index, str(faiss_path))
    return index_type


def _write_sqlite_fts(chunk_rows: List[Dict[str, Any]], db_path: Path) -> None:
    """Persist chunk metadata and an on-disk SQLite FTS5 BM25 index (no RAM chunk dict loading!)."""
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(str(db_path))
    try:
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        con.execute(
            """
            CREATE TABLE chunks (
                row_id INTEGER PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                article_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                outlet TEXT NOT NULL,
                year INTEGER NOT NULL,
                published_date_gregorian TEXT,
                published_date_shamsi TEXT,
                title_norm TEXT,
                chunk_text TEXT NOT NULL,
                wayback_url TEXT,
                original_url TEXT
            )
            """
        )
        con.execute("CREATE INDEX idx_chunks_outlet_year ON chunks(outlet, year)")
        con.execute("CREATE INDEX idx_chunks_year ON chunks(year)")
        con.execute(
            """
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                title_norm,
                chunk_text,
                content='chunks',
                content_rowid='row_id',
                tokenize='unicode61 remove_diacritics 0'
            )
            """
        )

        batch: List[Tuple[Any, ...]] = []
        for idx, c in enumerate(chunk_rows):
            batch.append(
                (
                    idx,
                    c["chunk_id"],
                    c["article_id"],
                    int(c["chunk_index"]),
                    c["outlet"],
                    int(c["year"]),
                    c["published_date_gregorian"] or "",
                    c["published_date_shamsi"] or "",
                    c["title_norm"] or "",
                    c["chunk_text"],
                    c["wayback_url"] or "",
                    c["original_url"] or "",
                )
            )
            if len(batch) >= 5000:
                con.executemany(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", batch
                )
                batch.clear()
        if batch:
            con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", batch)

        con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
        con.commit()
    finally:
        con.close()


def build_disk_indexes_from_existing(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Upgrade an existing chunks.parquet + embeddings.npy into FAISS + SQLite FTS5 on-disk indexes."""
    rag_dir = data_dir / "rag"
    chunks_path = rag_dir / "chunks.parquet"
    vectors_path = rag_dir / "embeddings.npy"
    meta_path = rag_dir / "index_meta.json"

    chunk_rows = pq.ParquetFile(chunks_path).read().to_pylist()
    vectors = np.load(vectors_path)

    faiss_path = rag_dir / "vectors.faiss"
    db_path = rag_dir / "chunks_fts.db"

    index_type = _write_faiss_index(vectors, faiss_path)
    _write_sqlite_fts(chunk_rows, db_path)

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update(
        {
            "num_chunks": len(chunk_rows),
            "embedding_dim": int(vectors.shape[1]),
            "vector_index": index_type,
            "faiss_path": str(faiss_path),
            "fts_db_path": str(db_path),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Built disk-backed FAISS (%s) + SQLite FTS5 indexes for %d chunks.", index_type, len(chunk_rows))
    return meta


def build_rag_index(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    max_words: int = 180,
    overlap_words: int = 35,
    embedder: Optional[Any] = None,
) -> Dict[str, Any]:
    """Chunk mined Afghan Persian articles, embed them, and write FAISS + SQLite FTS5 disk indexes."""
    articles_glob = str(data_dir / "articles" / "**" / "*.parquet")
    rag_dir = data_dir / "rag"
    rag_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT
            article_id,
            outlet,
            year,
            published_date_gregorian,
            published_date_shamsi,
            title_norm,
            body_norm,
            wayback_url,
            original_url
        FROM read_parquet('{articles_glob}', union_by_name=true, hive_partitioning=false)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY wayback_timestamp ASC) = 1
            AND ROW_NUMBER() OVER (PARTITION BY content_hash ORDER BY wayback_timestamp ASC) = 1
        ORDER BY year DESC, outlet, article_id
        """
    ).fetchall()

    chunk_rows: List[Dict[str, Any]] = []
    for row in rows:
        (
            article_id,
            outlet,
            year,
            pub_greg,
            pub_shamsi,
            title_norm,
            body_norm,
            wayback_url,
            original_url,
        ) = row
        chunks = chunk_dari_article(
            title=title_norm,
            body=body_norm,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        for idx, text in enumerate(chunks):
            chunk_rows.append(
                {
                    "chunk_id": f"{article_id}_c{idx:03d}",
                    "article_id": article_id,
                    "chunk_index": idx,
                    "outlet": outlet,
                    "year": int(year),
                    "published_date_gregorian": pub_greg or "",
                    "published_date_shamsi": pub_shamsi or "",
                    "title_norm": title_norm or "",
                    "chunk_text": text,
                    "wayback_url": wayback_url or "",
                    "original_url": original_url or "",
                }
            )

    if not chunk_rows:
        raise ValueError("No articles found to embed. Run `anaram extract` or `anaram wp-mine` first.")

    logger.info("Embedding %d Afghan Persian chunks from %d articles using %s...", len(chunk_rows), len(rows), model_name)
    _embedder = embedder or DariEmbedder(model_name=model_name)
    vectors = _embedder.embed_passages([c["chunk_text"] for c in chunk_rows])

    chunks_path = rag_dir / "chunks.parquet"
    vectors_path = rag_dir / "embeddings.npy"
    faiss_path = rag_dir / "vectors.faiss"
    db_path = rag_dir / "chunks_fts.db"
    meta_path = rag_dir / "index_meta.json"

    table = pa.Table.from_pylist(chunk_rows, schema=CHUNK_SCHEMA)
    pq.write_table(table, chunks_path, compression="zstd")
    np.save(vectors_path, vectors)
    index_type = _write_faiss_index(vectors, faiss_path)
    _write_sqlite_fts(chunk_rows, db_path)

    meta = {
        "model_name": model_name,
        "num_articles": len(rows),
        "num_chunks": len(chunk_rows),
        "embedding_dim": int(vectors.shape[1]),
        "vector_index": index_type,
        "chunks_path": str(chunks_path),
        "vectors_path": str(vectors_path),
        "faiss_path": str(faiss_path),
        "fts_db_path": str(db_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved disk-backed RAG index: %s", meta)
    return meta


class HybridDariRetriever:
    """Scalable disk-backed Hybrid Retriever: FAISS HNSW + SQLite FTS5 BM25 fused with RRF.

    Never loads all chunk dicts or builds BM25 in memory — stays lightweight under concurrency.
    """

    def __init__(
        self,
        data_dir: Path = DEFAULT_DATA_DIR,
        embedder: Optional[Any] = None,
        use_reranker: Optional[bool] = None,
    ):
        self.data_dir = data_dir
        self.rag_dir = data_dir / "rag"
        meta = json.loads((self.rag_dir / "index_meta.json").read_text(encoding="utf-8"))
        self.model_name = meta["model_name"]
        self.num_chunks = int(meta["num_chunks"])

        self.faiss_path = self.rag_dir / "vectors.faiss"
        self.db_path = self.rag_dir / "chunks_fts.db"
        self.geo_path = self.rag_dir / "geo.db"
        self.has_geo = self.geo_path.exists()

        # Auto-migrate legacy chunks.parquet + embeddings.npy seamlessly if disk indexes missing
        if not self.faiss_path.exists() or not self.db_path.exists():
            build_disk_indexes_from_existing(data_dir=data_dir)

        with sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True) as db:
            n_chunks, n_articles = db.execute("SELECT COUNT(*), COUNT(DISTINCT article_id) FROM chunks").fetchone()
        if n_chunks != self.num_chunks:
            raise ValueError("Search metadata and chunk database disagree. Rebuild the index.")
        self.index = faiss.read_index(str(self.faiss_path))
        self.legacy_complete = self.index.ntotal == n_chunks
        if not self.legacy_complete:
            logger.warning("MiniLM fallback disabled: %s vectors for %s chunks", self.index.ntotal, n_chunks)
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = 64
        self._embedder = embedder  # MiniLM is loaded only if the bge-m3 index or its server is missing
        self.v2 = None
        v2_dir = data_dir / "rag_v2"
        if embedder is None and (v2_dir / "index_meta.json").exists() and (v2_dir / "vectors.faiss").exists():
            self.v2 = faiss.read_index(str(v2_dir / "vectors.faiss"))
            self.v2_rows = np.load(v2_dir / "row_ids.npy")
            if self.v2.ntotal != n_articles or self.v2_rows.shape != (n_articles,) or (
                n_articles and (self.v2_rows.min() < 0 or self.v2_rows.max() >= n_chunks
                                or len(np.unique(self.v2_rows)) != n_articles)
            ):
                logger.warning("BGE index and article database disagree. Disabling BGE.")
                self.v2 = None
        # Default ON for real indexes, OFF for tiny synthetic unit-test dummy embedders
        self.use_reranker = (embedder is None) if use_reranker is None else bool(use_reranker)

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = DariEmbedder(model_name=self.model_name)
        return self._embedder

    def _connect_db(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        con.row_factory = sqlite3.Row
        if self.has_geo:
            con.execute("ATTACH DATABASE ? AS geo", (f"file:{self.geo_path}?mode=ro",))
        return con

    @staticmethod
    def _build_date_where(
        alias: str = "",
        outlet: Optional[str] = None,
        year: Optional[int] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        province_fa: Optional[str] = None,
        has_geo: bool = False,
    ) -> Tuple[List[str], List[Any]]:
        p = f"{alias}." if alias else ""
        where: List[str] = []
        params: List[Any] = []
        if outlet:
            where.append(f"{p}outlet = ?")
            params.append(outlet)
        if date_prefix:
            where.append(f"{p}published_date_gregorian LIKE ?")
            params.append(f"{date_prefix}%")
        elif start_date or end_date:
            if start_date:
                where.append(f"{p}published_date_gregorian >= ?")
                params.append(start_date)
            if end_date:
                where.append(f"{p}published_date_gregorian <= ?")
                params.append(end_date)
        elif year is not None:
            where.append(f"{p}year = ?")
            params.append(int(year))
        else:
            if start_year is not None:
                where.append(f"{p}year >= ?")
                params.append(int(start_year))
            if end_year is not None:
                where.append(f"{p}year <= ?")
                params.append(int(end_year))
        if province_fa:
            if has_geo:
                where.append(f"{p}article_id IN (SELECT article_id FROM geo.article_province WHERE province = ?)")
                params.append(province_fa)
            else:
                where.append(f"({p}title_norm LIKE ? OR {p}chunk_text LIKE ?)")
                params.extend([f"%{province_fa}%", f"%{province_fa}%"])
        return where, params

    def count_articles_in_scope(
        self,
        outlet: Optional[str] = None,
        year: Optional[int] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        province_fa: Optional[str] = None,
    ) -> int:
        """Exact count of unique archived articles matching the requested hard scope (used by zero-coverage gate)."""
        if self.num_chunks == 0:
            return 0
        where, params = self._build_date_where(
            outlet=outlet,
            year=year,
            date_prefix=date_prefix,
            start_date=start_date,
            end_date=end_date,
            start_year=start_year,
            end_year=end_year,
            province_fa=province_fa,
            has_geo=self.has_geo,
        )
        sql = "SELECT COUNT(DISTINCT article_id) FROM chunks"
        if where:
            sql += " WHERE " + " AND ".join(where)
        con = self._connect_db()
        try:
            row = con.execute(sql, params).fetchone()
            return int(row[0] or 0) if row else 0
        finally:
            con.close()

    def top_stories(self, outlet: Optional[str] = None, province_fa: Optional[str] = None, start_date: Optional[str] = None, end_date: Optional[str] = None, limit: int = 10, exclude: Optional[Sequence[str]] = None) -> List[RetrievedChunk]:
        """The most newsworthy distinct stories of a day, period or place.

        Importance = how much of the period's coverage is about the same thing (similar articles in both outlets) and whether the
        headline reports an event. Near-identical stories are shown once.
        """
        lo, hi = start_date, end_date
        if start_date and end_date and (dt.date.fromisoformat(end_date) - dt.date.fromisoformat(start_date)).days <= 7:
            # A day's big story is known by how much is written about it on the days around it
            lo, hi = (dt.date.fromisoformat(start_date) - dt.timedelta(days=3)).isoformat(), (dt.date.fromisoformat(end_date) + dt.timedelta(days=3)).isoformat()
        where, params = self._build_date_where(alias="c", outlet=outlet, start_date=lo, end_date=hi, province_fa=province_fa, has_geo=self.has_geo)
        con = self._connect_db()
        try:
            rows = [dict(r) for r in con.execute(
                "SELECT c.*, MIN(c.row_id) AS first_row FROM chunks c" + (" WHERE " + " AND ".join(where) if where else "") + " GROUP BY c.article_id ORDER BY c.published_date_gregorian DESC LIMIT 6000", params)]
        finally:
            con.close()
        if not rows:
            return []
        n = len(rows)
        days = np.array([np.datetime64(r["published_date_gregorian"][:10]) for r in rows])
        score = np.zeros(n)
        vec = None
        if self.v2 is not None:
            if not hasattr(self, "_v2_pos"):
                self._v2_pos = {int(r): i for i, r in enumerate(self.v2_rows)}
                self._v2_vec = np.load(self.data_dir / "rag_v2" / "vectors.f16.npy", mmap_mode="r")
            pos = np.array([self._v2_pos.get(int(r["first_row"]), 0) for r in rows])
            vec = np.asarray(self._v2_vec[np.sort(pos)], dtype=np.float32)[np.argsort(np.argsort(pos))]
            for i in range(0, n, 500):  # how many articles within 4 days tell the same story
                sim = vec[i:i + 500] @ vec.T
                near = np.abs((days[i:i + 500, None] - days[None, :]).astype(int)) <= 4
                score[i:i + 500] = np.log1p(((sim >= 0.78) & near).sum(1) - 1)
        for i, r in enumerate(rows):
            title = r["title_norm"] or ""
            score[i] += 1.2 * bool(_EVENT_HEADLINE.search(title)) - 1.2 * bool(_OPINION_HEADLINE.search(title)) + (0.3 if province_fa and province_fa in title else 0.0)
        order, kept, skip = np.argsort(-score, kind="stable"), [], set(exclude or ())
        seen = [i for i, r in enumerate(rows) if r["article_id"] in skip]
        for i in order:
            if (start_date and rows[i]["published_date_gregorian"][:10] < start_date) or (end_date and rows[i]["published_date_gregorian"][:10] > end_date) or rows[i]["article_id"] in skip:
                continue
            if vec is not None and seen and float((vec[seen] @ vec[i]).max()) >= 0.80:
                continue
            if vec is not None and kept and float((vec[kept] @ vec[i]).max()) >= 0.80:
                continue
            kept.append(int(i))
            if len(kept) >= limit:
                break
        return [RetrievedChunk(chunk_id=r["chunk_id"], article_id=r["article_id"], outlet=r["outlet"], year=int(r["year"]), published_date_gregorian=r["published_date_gregorian"],
                               published_date_shamsi=r["published_date_shamsi"], title_norm=r["title_norm"], chunk_text=r["chunk_text"], wayback_url=r["wayback_url"],
                               score=float(score[i]), dense_score=0.0, bm25_score=0.0, rerank_score=None) for i, r in ((k, rows[k]) for k in kept)]

    def _search_fts(
        self,
        con: sqlite3.Connection,
        query: str,
        limit: int,
        outlet: Optional[str] = None,
        year: Optional[int] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        province_fa: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        effective_q = translate_query_to_afghan_persian(query)
        tokens = tokenize_dari(effective_q)
        if not tokens:
            return []
        # Very common words («افغانستان», «سال») match most of the archive: slow, and they carry no information
        tokens = list(dict.fromkeys(tokens))
        names = get_name_index(self.data_dir)
        if names is not None:
            rare = [t for t in tokens if t not in _FA_STOP and names.vocab.get(t, 0) <= 12000]
            mid = [t for t in tokens if t not in rare and t not in _FA_STOP and names.vocab.get(t, 0) <= 40000]
            tokens = rare + mid[: max(0, 2 - len(rare))] or tokens
        # Safe FTS5 OR query over quoted tokens (prevents FTS syntax errors on punctuation)
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:14])
        where = ["chunks_fts MATCH ?"]
        params: List[Any] = [fts_expr]
        extra_w, extra_p = self._build_date_where(
            alias="c",
            outlet=outlet,
            year=year,
            date_prefix=date_prefix,
            start_date=start_date,
            end_date=end_date,
            start_year=start_year,
            end_year=end_year,
            province_fa=province_fa,
            has_geo=self.has_geo,
        )
        where.extend(extra_w)
        params.extend(extra_p)
        params.append(int(limit))

        sql = f"""
            SELECT c.row_id, -bm25(chunks_fts) AS bm25_pos
            FROM chunks_fts
            JOIN chunks c ON c.row_id = chunks_fts.rowid
            WHERE {' AND '.join(where)}
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
        """
        try:
            rows = con.execute(sql, params).fetchall()
            return [(int(r["row_id"]), float(r["bm25_pos"])) for r in rows]
        except sqlite3.OperationalError as exc:
            logger.debug("FTS5 query fallback (%s)", exc)
            return []

    def _search_dense(
        self,
        con: sqlite3.Connection,
        query: str,
        limit: int,
        outlet: Optional[str] = None,
        year: Optional[int] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        province_fa: Optional[str] = None,
        raw_question: Optional[str] = None,
        diagnostics: Optional[Dict[str, str]] = None,
    ) -> List[Tuple[int, float]]:
        if self.num_chunks == 0:
            return []
        has_filter = any(
            x is not None for x in (outlet, year, date_prefix, start_date, end_date, start_year, end_year, province_fa)
        )
        if date_prefix or start_date or province_fa:
            fetch_k = min(self.num_chunks, max(limit * 60, 3000))
        elif has_filter:
            fetch_k = min(self.num_chunks, max(limit * 15, 600))
        else:
            fetch_k = min(self.num_chunks, limit)
        v2_vec = gpu_embed(raw_question or query) if self.v2 is not None else None
        if diagnostics is not None:
            diagnostics["dense"] = "bge_m3" if v2_vec is not None else (
                "minilm_fallback" if self.legacy_complete else "lexical_only_stale_minilm")
        if v2_vec is None and not self.legacy_complete:
            return []
        if v2_vec is not None:  # article-level bge-m3: understands the question in either language, no translation needed
            scores, pos = self.v2.search(v2_vec, min(self.v2.ntotal, max(fetch_k, 4000 if has_filter else 1)))
            ids = self.v2_rows[pos]
        else:
            q_vec = self.embedder.embed_query(translate_query_to_afghan_persian(query)).reshape(1, -1).astype(np.float32)
            scores, ids = self.index.search(q_vec, max(1, fetch_k))

        raw_pairs = [
            (int(rid), float(sc))
            for rid, sc in zip(ids[0], scores[0])
            if rid >= 0
        ]
        if not raw_pairs:
            return []
        if not has_filter:
            return raw_pairs[:limit]

        # Filter candidate IDs via indexed SQLite lookup (chunked to stay below SQLite 999-param limit)
        allowed: set[int] = set()
        id_list = [rid for rid, _ in raw_pairs]
        extra_where, extra_params = self._build_date_where(
            outlet=outlet,
            year=year,
            date_prefix=date_prefix,
            start_date=start_date,
            end_date=end_date,
            start_year=start_year,
            end_year=end_year,
            province_fa=province_fa,
            has_geo=self.has_geo,
        )
        extra_sql = (" AND " + " AND ".join(extra_where)) if extra_where else ""

        for i in range(0, len(id_list), 500):
            batch_ids = id_list[i : i + 500]
            placeholders = ",".join("?" for _ in batch_ids)
            rows = con.execute(
                f"SELECT row_id FROM chunks WHERE row_id IN ({placeholders}){extra_sql}",
                batch_ids + extra_params,
            ).fetchall()
            allowed.update(int(r["row_id"]) for r in rows)

        return [(rid, sc) for rid, sc in raw_pairs if rid in allowed][:limit]

    def search(
        self,
        query: str,
        top_k: int = 5,
        outlet: Optional[str] = None,
        year: Optional[int] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        province_fa: Optional[str] = None,
        afghan_only: bool = False,
        rerank_query: Optional[str] = None,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        if self.num_chunks == 0:
            return []

        candidate_k = max(top_k * 10, 80)
        con = self._connect_db()
        try:
            diagnostics: Dict[str, str] = {}
            dense_hits = self._search_dense(
                con,
                query,
                limit=candidate_k,
                outlet=outlet,
                year=year,
                date_prefix=date_prefix,
                start_date=start_date,
                end_date=end_date,
                start_year=start_year,
                end_year=end_year,
                province_fa=province_fa,
                raw_question=rerank_query, diagnostics=diagnostics,
            )
            fts_hits = self._search_fts(
                con,
                query,
                limit=candidate_k,
                outlet=outlet,
                year=year,
                date_prefix=date_prefix,
                start_date=start_date,
                end_date=end_date,
                start_year=start_year,
                end_year=end_year,
                province_fa=province_fa,
            )

            dense_score_map = {rid: sc for rid, sc in dense_hits}
            bm25_score_map = {rid: sc for rid, sc in fts_hits}

            rrf_scores: Dict[int, float] = {}
            for rank, (rid, _) in enumerate(dense_hits, start=1):
                rrf_scores[rid] = rrf_scores.get(rid, 0.0) + (1.0 / (rrf_k + rank))
            for rank, (rid, _) in enumerate(fts_hits, start=1):
                rrf_scores[rid] = rrf_scores.get(rid, 0.0) + (1.25 / (rrf_k + rank))

            if not rrf_scores:
                return []

            ranked_ids = sorted(rrf_scores.keys(), key=lambda rid: rrf_scores[rid], reverse=True)
            pool_size = 90 if (self.use_reranker or afghan_only) else top_k  # chunks; several belong to one article
            fetch_ids = ranked_ids[:pool_size]
            placeholders = ",".join("?" for _ in fetch_ids)
            rows_by_id = {
                int(r["row_id"]): dict(r)
                for r in con.execute(
                    f"SELECT * FROM chunks WHERE row_id IN ({placeholders})", fetch_ids
                ).fetchall()
            }

            afghan_re = re.compile(AFGHAN_SCOPE_REGEX) if afghan_only else None
            foreign_title_re = re.compile(r"(ترامپ|اسرائیل|غزه|اوکراین|خاورمیانه|لبنان|سوریه|روسیه|نتانیاهو)") if afghan_only else None

            candidates: List[RetrievedChunk] = []
            seen_articles: set[str] = set()
            for rid in fetch_ids:
                c = rows_by_id.get(rid)
                if not c:
                    continue
                # Deduplicate multiple chunks from the same article in the candidate pool so top_k spans diverse sources
                aid = str(c.get("article_id") or "")
                if aid in seen_articles:
                    continue
                if afghan_only and afghan_re and foreign_title_re:
                    title_txt = c.get("title_norm") or ""
                    body_txt = c.get("chunk_text") or ""
                    if foreign_title_re.search(title_txt) and not afghan_re.search(title_txt):
                        continue
                    if not afghan_re.search(f"{title_txt} {body_txt}"):
                        continue
                seen_articles.add(aid)
                candidates.append(
                    RetrievedChunk(
                        chunk_id=c["chunk_id"],
                        article_id=aid,
                        outlet=c["outlet"],
                        year=int(c["year"]),
                        published_date_gregorian=c["published_date_gregorian"],
                        published_date_shamsi=c["published_date_shamsi"],
                        title_norm=c["title_norm"],
                        chunk_text=c["chunk_text"],
                        wayback_url=c["wayback_url"],
                        score=float(rrf_scores[rid]),
                        dense_score=float(dense_score_map.get(rid, 0.0)),
                        bm25_score=float(bm25_score_map.get(rid, 0.0)),
                        rerank_score=None,
                        dense_backend=diagnostics["dense"],
                        rerank_backend="unavailable" if self.use_reranker else "disabled",
                    )
                )
                if len(candidates) >= RERANK_POOL:
                    break

            # Cross-encoder reranking of the deduplicated pool: GPU server first, CPU model as fallback
            if self.use_reranker and candidates:
                q_for_rr = (rerank_query or query).strip()
                docs = [f"{ch.title_norm}\n{ch.chunk_text[:600]}" for ch in candidates]
                scores = gpu_rerank(q_for_rr, docs)
                backend = "gpu"
                if scores is None:
                    backend = "cpu"
                    rr = get_multilingual_reranker()
                    if rr is not None:
                        candidates, docs = candidates[:20], docs[:20]
                        try:
                            scores = [float(s) for s in rr.rerank(q_for_rr, docs)]
                        except Exception as exc:
                            logger.warning("Reranker scoring failed (%s); keeping RRF order.", exc)
                if scores is not None and len(scores) == len(candidates) and all(math.isfinite(x) for x in scores):
                    for ch, sc in zip(candidates, scores):
                        ch.rerank_backend = backend
                        ch.rerank_score = round(sc, 4)
                    candidates.sort(key=lambda ch: ch.rerank_score, reverse=True)

            return candidates[:top_k]
        finally:
            con.close()
