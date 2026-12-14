from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rank_bm25 import BM25Okapi

from anaram.config import DEFAULT_DATA_DIR
from anaram.normalize import normalize_dari

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def tokenize_dari(text: str) -> List[str]:
    """Simple, clean Dari word tokenizer preserving ZWNJ inside words."""
    norm = normalize_dari(text)
    return re.findall(r"[\u0600-\u06ff\u200c0-9]+", norm)


def chunk_dari_article(
    title: str,
    body: str,
    max_words: int = 180,
    overlap_words: int = 35,
) -> List[str]:
    """Split a Dari article into overlapping paragraph/word-aware chunks prefixed with title."""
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
    """Wrapper around fastembed multilingual ONNX models (fast on CPU/Apple Silicon)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._use_e5_prefix = "e5" in model_name.lower()
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        inputs = [f"passage: {t}" for t in texts] if self._use_e5_prefix else texts
        vecs: List[np.ndarray] = []
        total = len(inputs)
        for i, vec in enumerate(self._model.embed(inputs, batch_size=batch_size), start=1):
            vecs.append(vec)
            if i % 5000 == 0 or i == total:
                logger.info("Embedded %d / %d Dari chunks (%.1f%%)", i, total, 100.0 * i / total)
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def embed_query(self, query: str) -> np.ndarray:
        norm_q = normalize_dari(query)
        q_in = f"query: {norm_q}" if self._use_e5_prefix else norm_q
        vec = list(self._model.embed([q_in]))[0]
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr)) + 1e-12
        return arr / norm


def build_rag_index(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    max_words: int = 180,
    overlap_words: int = 35,
) -> Dict[str, Any]:
    """Chunk mined Dari articles, compute multilingual embeddings, and persist index to data/rag/."""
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
        FROM read_parquet('{articles_glob}', union_by_name=true)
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
        raise ValueError("No articles found to embed. Run `anaram extract` first.")

    logger.info("Embedding %d Dari chunks from %d articles using %s...", len(chunk_rows), len(rows), model_name)
    embedder = DariEmbedder(model_name=model_name)
    vectors = embedder.embed_passages([c["chunk_text"] for c in chunk_rows])

    chunks_path = rag_dir / "chunks.parquet"
    vectors_path = rag_dir / "embeddings.npy"
    meta_path = rag_dir / "index_meta.json"

    table = pa.Table.from_pylist(chunk_rows, schema=CHUNK_SCHEMA)
    pq.write_table(table, chunks_path, compression="zstd")
    np.save(vectors_path, vectors)

    meta = {
        "model_name": model_name,
        "num_articles": len(rows),
        "num_chunks": len(chunk_rows),
        "embedding_dim": int(vectors.shape[1]),
        "chunks_path": str(chunks_path),
        "vectors_path": str(vectors_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved RAG index: %s", meta)
    return meta


class HybridDariRetriever:
    """Hybrid Dense (multilingual-e5) + Lexical (BM25) retriever with Reciprocal Rank Fusion."""

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR):
        self.rag_dir = data_dir / "rag"
        meta = json.loads((self.rag_dir / "index_meta.json").read_text(encoding="utf-8"))
        self.model_name = meta["model_name"]
        self.chunks: List[Dict[str, Any]] = pq.ParquetFile(self.rag_dir / "chunks.parquet").read().to_pylist()
        self.vectors: np.ndarray = np.load(self.rag_dir / "embeddings.npy")
        self.embedder = DariEmbedder(model_name=self.model_name)

        tokenized_corpus = [tokenize_dari(c["chunk_text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 5,
        outlet: Optional[str] = None,
        year: Optional[int] = None,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        if not self.chunks:
            return []

        eligible_indices = [
            i
            for i, c in enumerate(self.chunks)
            if (outlet is None or c["outlet"] == outlet) and (year is None or int(c["year"]) == int(year))
        ]
        if not eligible_indices:
            return []

        q_vec = self.embedder.embed_query(query).astype(np.float64)
        dense_scores_all = np.einsum("ij,j->i", self.vectors.astype(np.float64), q_vec)

        q_tokens = tokenize_dari(query)
        bm25_scores_all = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))

        # Rank eligible indices by dense score and BM25 score
        dense_ranked = sorted(eligible_indices, key=lambda i: float(dense_scores_all[i]), reverse=True)
        bm25_ranked = sorted(eligible_indices, key=lambda i: float(bm25_scores_all[i]), reverse=True)

        dense_rank_map = {idx: rank + 1 for rank, idx in enumerate(dense_ranked)}
        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}

        scored: List[Tuple[float, int]] = []
        for idx in eligible_indices:
            rrf = (1.0 / (rrf_k + dense_rank_map[idx])) + (1.0 / (rrf_k + bm25_rank_map[idx]))
            scored.append((rrf, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: List[RetrievedChunk] = []
        for rrf_score, idx in scored[:top_k]:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    article_id=c["article_id"],
                    outlet=c["outlet"],
                    year=int(c["year"]),
                    published_date_gregorian=c["published_date_gregorian"],
                    published_date_shamsi=c["published_date_shamsi"],
                    title_norm=c["title_norm"],
                    chunk_text=c["chunk_text"],
                    wayback_url=c["wayback_url"],
                    score=float(rrf_score),
                    dense_score=float(dense_scores_all[idx]),
                    bm25_score=float(bm25_scores_all[idx]),
                )
            )
        return results
