"""HTTP API + dashboard served from inside the live multi-camera process (shared memory, no files polled).

GET /                      dashboard
GET /api/health            200 {"status": "ok"} if every camera delivers frames, else 503 with details
GET /api/state             counts, mode, FPS, latency, reconnects per camera; inference and memory stats
GET /api/events?limit=50   most recent crossing / returning-person events
GET /api/snapshot/{cam}    latest annotated frame (JPEG, about snapshot_hz)
GET /metrics               Prometheus text format
"""

from __future__ import annotations

import threading
from pathlib import Path

DASHBOARD = Path(__file__).parent / "dashboard" / "live.html"


def create_live_app(svc):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

    app = FastAPI(title="EdgeCount live", version="3.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health():
        st = svc.state()
        body = {
            "status": st["status"],
            "uptime_s": st["uptime_s"],
            "cameras": {c["name"]: {"healthy": c["healthy"], **c["source"]} for c in st["cameras"]},
        }
        return JSONResponse(body, status_code=200 if st["status"] == "ok" else 503)

    @app.get("/api/state")
    def state():
        return svc.state()

    @app.get("/api/events")
    def events(limit: int = 50):
        ev = list(svc.recent)
        return JSONResponse(ev[-max(1, min(limit, 200)) :][::-1])

    @app.get("/api/snapshot/{cam}")
    def snapshot(cam: str):
        jpg = svc.snapshots.get(cam)
        if jpg is None:
            raise HTTPException(404, "no frame yet")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        st = svc.state()
        out = [
            "# TYPE edgecount_up gauge",
            f"edgecount_up {1 if st['status'] == 'ok' else 0}",
            "# TYPE edgecount_uptime_seconds gauge",
            f"edgecount_uptime_seconds {st['uptime_s']}",
            "# TYPE edgecount_rss_megabytes gauge",
            f"edgecount_rss_megabytes {st['rss_mb'] or 0}",
            "# TYPE edgecount_infer_ms_p50 gauge",
            f"edgecount_infer_ms_p50 {st['infer_ms_p50'] or 0}",
        ]
        for c in st["cameras"]:
            lab = f'camera="{c["name"]}"'
            out += [
                f"edgecount_camera_fps{{{lab}}} {c['fps']}",
                f"edgecount_camera_healthy{{{lab}}} {int(c['healthy'])}",
                f"edgecount_camera_reconnects_total{{{lab}}} {c['source']['reconnects']}",
                f"edgecount_camera_frames_total{{{lab}}} {c['frames']}",
                f"edgecount_camera_latency_ms_p95{{{lab}}} {c['latency_ms_p95'] or 0}",
                f"edgecount_camera_people{{{lab}}} {c['people_now']}",
            ]
            for line, v in c["counts"].items():
                out += [
                    f'edgecount_line_in_total{{{lab},line="{line}"}} {v["in"]}',
                    f'edgecount_line_out_total{{{lab},line="{line}"}} {v["out"]}',
                ]
        return "\n".join(out) + "\n"

    return app


def serve_in_thread(svc, host: str = "0.0.0.0", port: int = 8080):
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(create_live_app(svc), host=host, port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True, name="api")
    t.start()
    return server
