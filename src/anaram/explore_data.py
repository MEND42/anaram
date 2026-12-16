"""Data for Explore > Charts and Explore > Network. The numbers are prepared by scripts/build_explore.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import duckdb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

_DAY = r"^\d{4}-\d{2}-\d{2}$"


def add_explore_routes(app: FastAPI, data_dir: Path) -> None:
    base = data_dir / "analysis" / "explore"

    @app.get("/api/explore/{name}.json")
    def api_explore_file(name: str) -> FileResponse:
        path = base / f"{name}.json"
        if name not in ("charts", "network") or not path.exists():
            raise HTTPException(status_code=404, detail="Not built yet. Run: python scripts/build_explore.py")
        return FileResponse(path, media_type="application/json", headers={"Cache-Control": "private, max-age=300"})

    @app.get("/api/explore/articles")
    def api_explore_articles(
        ids: str = Query(..., pattern=r"^[a-z]\d{1,3}(,[a-z]\d{1,3})?$"),
        start: str = Query("2014-01-01", pattern=_DAY),
        end: str = Query("2099-12-31", pattern=_DAY),
        lead: bool = False,
        limit: int = Query(12, ge=1, le=40),
    ) -> Dict[str, Any]:
        """Articles that contain one name, or both names of a pair. `lead`: only in the headline or opening, as the network counts them."""
        path = base / "mentions.parquet"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Not built yet.")
        want = sorted(set(ids.split(",")))
        con = duckdb.connect()
        try:
            rows = con.execute(
                f"""WITH x AS (SELECT article_id, any_value(outlet) outlet, any_value(d) d, any_value(title) title, any_value(url) url, sum(lead::int) leads
                     FROM read_parquet(?) WHERE id IN ({','.join('?' * len(want))}) AND d BETWEEN ? AND ? {'AND lead' if lead else ''} GROUP BY article_id HAVING count(*) = ?)
                    SELECT *, count(*) OVER () AS total FROM x ORDER BY leads DESC, d DESC LIMIT ?""",
                [str(path), *want, start, end, len(want), limit],
            ).fetchall()
        finally:
            con.close()
        return {"total": rows[0][6] if rows else 0, "articles": [{"id": r[0], "outlet": r[1], "date": r[2], "title": r[3], "url": r[4]} for r in rows]}
