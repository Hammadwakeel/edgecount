"""FastAPI service over a run's output directory (works while the run is live or afterwards).

Endpoints:
  GET /                       dashboard (single HTML page, no external assets)
  GET /api/state              live counts, occupancy, FPS/latency per source (state.json)
  GET /api/hourly             crossing counts per hour/source/line from events.jsonl
  GET /api/events?limit=50    most recent events
  GET /api/summary            summary.json of a finished run
  GET /api/heatmap/{source}   latest heatmap overlay image (JPEG)
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .events import hourly_counts, read_jsonl

DASHBOARD = Path(__file__).parent / "dashboard" / "index.html"


def create_app(run_dir: str | Path) -> FastAPI:
    root = Path(run_dir)
    app = FastAPI(title="EdgeCount", version="0.1.0")

    def _json(name: str) -> dict:
        p = root / name
        if not p.is_file():
            raise HTTPException(404, f"{name} not found (is the run started?)")
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            raise HTTPException(503, f"{name} is being written, retry") from exc

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD.read_text(encoding="utf-8")

    @app.get("/api/state")
    def state() -> dict:
        return _json("state.json")

    @app.get("/api/summary")
    def summary() -> dict:
        return _json("summary.json")

    @app.get("/api/hourly")
    def hourly() -> JSONResponse:
        return JSONResponse(hourly_counts(read_jsonl(root / "events.jsonl")))

    @app.get("/api/events")
    def events(limit: int = 50) -> JSONResponse:
        ev = read_jsonl(root / "events.jsonl")
        return JSONResponse(ev[-max(1, min(limit, 1000)) :][::-1])

    @app.get("/api/heatmap/{source}")
    def heatmap(source: str) -> FileResponse:
        if "/" in source or "\\" in source or source.startswith("."):
            raise HTTPException(400, "bad source name")
        p = root / f"heatmap_{source}.jpg"
        if not p.is_file():
            raise HTTPException(404, "no heatmap yet")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    return app
