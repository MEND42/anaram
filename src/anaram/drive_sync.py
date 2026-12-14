from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import subprocess
import time
from typing import Dict, Optional

import duckdb
from anaram.config import DEFAULT_DATA_DIR

logger = logging.getLogger(__name__)

DRIVE_SUBFOLDERS = [
    "01_cdx_manifests",
    "02_articles_parquet",
    "03_embeddings_rag",
    "04_training_sets",
]

_ID_RE = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)")


def _run_gdrive(args: list[str], retries: int = 5, retry_wait: float = 15.0) -> str:
    """Run the authenticated gdrive CLI with exponential backoff on API rate limits."""
    cmd = ["gdrive", *args]
    for attempt in range(1, retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return proc.stdout.strip()
        stderr = (proc.stderr or proc.stdout).strip()
        if "rateLimitExceeded" in stderr and attempt < retries:
            wait = retry_wait * attempt
            logger.warning("Google Drive rate limit hit; retrying in %.1fs...", wait)
            time.sleep(wait)
            continue
        raise RuntimeError(f"gdrive command failed ({' '.join(cmd)}): {stderr}")
    raise RuntimeError(f"gdrive command failed after {retries} retries")


def _extract_id(output: str) -> str:
    """Parse file/folder ID from either JSON or human-readable gdrive CLI output."""
    text = output.strip()
    if text.startswith("{"):
        data = json.loads(text)
        if "id" in data:
            return str(data["id"])
    m = _ID_RE.search(text)
    if m:
        return m.group(1)
    # Fallback: last token if simple format
    raise ValueError(f"Could not parse Drive ID from gdrive output: {output}")


def _find_folder_id(name: str, parent_id: Optional[str] = None) -> Optional[str]:
    args = ["readonly", "search", "--name-exact", name, "--type", "folder", "--json"]
    if parent_id:
        args.extend(["--parent-id", parent_id])
    raw = _run_gdrive(args)
    if not raw:
        return None
    items = json.loads(raw)
    if isinstance(items, dict):
        items = items.get("files", [])
    for item in items:
        if item.get("name") == name:
            return item.get("id")
    return None


def _ensure_folder(name: str, parent_id: Optional[str] = None) -> str:
    existing = _find_folder_id(name, parent_id=parent_id)
    if existing:
        return existing
    args = ["mutate", "mkdir", name]
    if parent_id:
        args.extend(["--parent", parent_id])
    raw = _run_gdrive(args)
    return _extract_id(raw)


def ensure_drive_layout(
    root_name: str = "Anaram",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, str]:
    """Ensure Anaram/ and its 4 standard subfolders exist on Google Drive."""
    state_path = data_dir / "drive_folders.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, str] = {}
    if state_path.exists():
        cached = json.loads(state_path.read_text(encoding="utf-8"))
        if cached.get("root") and all(k in cached for k in DRIVE_SUBFOLDERS):
            return cached

    root_id = cached.get("root") or _ensure_folder(root_name)
    mapping: Dict[str, str] = {"root": root_id}
    for sub in DRIVE_SUBFOLDERS:
        mapping[sub] = cached.get(sub) or _ensure_folder(sub, parent_id=root_id)

    state_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def upload_or_update_file(
    local_path: Path,
    parent_folder_id: str,
    remote_name: Optional[str] = None,
    mime_type: Optional[str] = None,
) -> str:
    """Upload a local file into Google Drive folder, or update it in-place if present."""
    target_name = remote_name or local_path.name
    raw = _run_gdrive(
        [
            "readonly",
            "search",
            "--name-exact",
            target_name,
            "--parent-id",
            parent_folder_id,
            "--json",
        ]
    )
    items = json.loads(raw) if raw else []
    if isinstance(items, dict):
        items = items.get("files", [])

    existing_id = items[0]["id"] if items else None
    if existing_id:
        args = ["mutate", "update", existing_id, str(local_path)]
        if mime_type:
            args.extend(["--mime-type", mime_type])
        _run_gdrive(args)
        logger.info("Updated %s on Google Drive (%s)", target_name, existing_id)
        return existing_id

    args = ["mutate", "upload", str(local_path), "--parent", parent_folder_id]
    if mime_type:
        args.extend(["--mime-type", mime_type])
    out = _run_gdrive(args)
    file_id = _extract_id(out)
    logger.info("Uploaded %s to Google Drive (%s)", target_name, file_id)
    return file_id


def _export_consolidated_parquets(data_dir: Path) -> Dict[str, Path]:
    """Create globally deduplicated single-file Parquet bundles for fast Drive/Colab loading."""
    bundles_dir = data_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    exported: Dict[str, Path] = {}

    manifests_glob = str(data_dir / "manifests" / "**" / "*.parquet")
    if list((data_dir / "manifests").glob("**/*.parquet")):
        out_m = bundles_dir / "anaram_manifests_all.parquet"
        con.execute(
            f"""
            COPY (
                SELECT *
                FROM read_parquet('{manifests_glob}', union_by_name=true)
                QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY timestamp ASC) = 1
                ORDER BY outlet, year, timestamp
            ) TO '{out_m}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        exported["01_cdx_manifests"] = out_m

    articles_glob = str(data_dir / "articles" / "**" / "*.parquet")
    if list((data_dir / "articles").glob("**/*.parquet")):
        out_a = bundles_dir / "anaram_articles_all.parquet"
        con.execute(
            f"""
            COPY (
                SELECT *
                FROM read_parquet('{articles_glob}', union_by_name=true)
                QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY wayback_timestamp ASC) = 1
                    AND ROW_NUMBER() OVER (PARTITION BY content_hash ORDER BY wayback_timestamp ASC) = 1
                ORDER BY outlet, year, published_date_gregorian
            ) TO '{out_a}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        exported["02_articles_parquet"] = out_a

    return exported


def sync_directory_to_drive(
    data_dir: Path = DEFAULT_DATA_DIR,
    root_name: str = "Anaram",
) -> Dict[str, int]:
    """Sync consolidated Parquet lakehouse, RAG index, and training sets cleanly to Google Drive."""
    folders = ensure_drive_layout(root_name=root_name, data_dir=data_dir)
    counts = {k: 0 for k in DRIVE_SUBFOLDERS}

    # 1) Upload globally deduplicated master Parquet bundles for manifests & articles (fast & Colab-ready)
    bundles = _export_consolidated_parquets(data_dir=data_dir)
    for folder_key, bundle_path in bundles.items():
        upload_or_update_file(bundle_path, parent_folder_id=folders[folder_key])
        counts[folder_key] += 1

    # 2) Upload RAG embeddings index & training JSONL datasets
    for folder_key, local_root in [
        ("03_embeddings_rag", data_dir / "rag"),
        ("04_training_sets", data_dir / "training"),
    ]:
        if not local_root.exists():
            continue
        parent_id = folders[folder_key]
        for path in sorted(local_root.iterdir()):
            if not path.is_file():
                continue
            mime = "application/vnd.google.colaboratory" if path.suffix == ".ipynb" else None
            upload_or_update_file(path, parent_folder_id=parent_id, mime_type=mime)
            counts[folder_key] += 1

    return counts
