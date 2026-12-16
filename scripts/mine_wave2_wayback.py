#!/usr/bin/env python3
"""Wave 2: Priority-ordered Wayback extraction for TOLOnews -> Pajhwok -> BBC -> Azadi -> Afghanistan Intl."""
from __future__ import annotations

import logging
from pathlib import Path
import time

from anaram.extractor import extract_from_manifest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("mine_wave2")

PRIORITY_PLAN = [
    ("tolonews_dari", 60),
    ("pajhwok_dari", 60),
    ("bbc_dari", 40),
    ("azadi_radio", 40),
    ("afghanistan_intl", 40),
]


def main() -> None:
    data_dir = Path("/Users/gandom/.gemini/antigravity/scratch/anaram/data")
    t0 = time.time()
    max_runtime_s = 720  # 12-minute soft budget so Wave 2 aligns cleanly with Wave 1 completion

    for outlet, per_year in PRIORITY_PLAN:
        mdir = data_dir / "manifests" / f"outlet={outlet}"
        if not mdir.exists():
            continue
        manifests = sorted(mdir.glob("year=*.parquet"), reverse=True)
        logger.info("=== Wave 2 Outlet: %s (%d manifests, target=%d/yr) ===", outlet, len(manifests), per_year)
        for mp in manifests:
            if time.time() - t0 > max_runtime_s:
                logger.info("Reached %.0fs soft budget; stopping cleanly with all completed years saved.", max_runtime_s)
                return
            try:
                extract_from_manifest(
                    manifest_path=mp,
                    max_articles=per_year,
                    min_words=40,
                    delay_seconds=0.45,
                    afghan_only=True,
                    data_dir=data_dir,
                )
            except Exception as exc:
                logger.warning("Manifest %s failed (%s); continuing.", mp.name, exc)
    logger.info("Wave 2 completed all priority outlets in %.1f min", (time.time() - t0) / 60.0)


if __name__ == "__main__":
    main()
