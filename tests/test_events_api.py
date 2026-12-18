import json

import pytest

from edgecount.events import EventLogger, hourly_counts, read_jsonl


def test_logger_writes_csv_and_jsonl(tmp_path):
    lg = EventLogger(tmp_path)
    lg.log(source="cam", frame=3, event="cross", name="door", track_id=5, direction="in", count_in=1, count_out=0)
    lg.close()
    rows = read_jsonl(tmp_path / "events.jsonl")
    assert rows[0]["direction"] == "in" and rows[0]["track_id"] == 5
    assert "T" in rows[0]["ts"] and ("+" in rows[0]["ts"] or "Z" in rows[0]["ts"] or "-" in rows[0]["ts"][19:])
    csv_lines = (tmp_path / "events.csv").read_text().strip().splitlines()
    assert csv_lines[0].startswith("ts,source,frame") and len(csv_lines) == 2


def test_hourly_counts():
    ev = [
        {"ts": "2026-12-19T09:15:00+05:00", "event": "cross", "source": "a", "name": "door", "direction": "in"},
        {"ts": "2026-12-19T09:59:59+05:00", "event": "cross", "source": "a", "name": "door", "direction": "out"},
        {"ts": "2026-12-19T09:30:00+05:00", "event": "cross", "source": "a", "name": "door", "direction": "in"},
        {"ts": "2026-12-19T10:00:00+05:00", "event": "cross", "source": "a", "name": "door", "direction": "in"},
        {"ts": "2026-12-19T10:00:00+05:00", "event": "zone_enter", "source": "a", "name": "z"},
        {"ts": "garbage", "event": "cross", "direction": "in"},
    ]
    assert hourly_counts(ev) == [
        {"hour": "2026-12-19T09:00", "source": "a", "line": "door", "in": 2, "out": 1},
        {"hour": "2026-12-19T10:00", "source": "a", "line": "door", "in": 1, "out": 0},
    ]


def test_read_jsonl_tolerates_partial_line(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_text('{"a": 1}\n{"b":')
    assert read_jsonl(p) == [{"a": 1}]
    assert read_jsonl(tmp_path / "missing.jsonl") == []


def test_api_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from edgecount.api import create_app

    (tmp_path / "state.json").write_text(json.dumps({"sources": {"cam": {"lines": {"door": {"in": 2, "out": 1}}}}}))
    lg = EventLogger(tmp_path)
    lg.log(source="cam", event="cross", name="door", direction="in", track_id=1)
    lg.close()
    c = TestClient(create_app(tmp_path))
    assert c.get("/").status_code == 200 and "EdgeCount" in c.get("/").text
    assert c.get("/api/state").json()["sources"]["cam"]["lines"]["door"]["in"] == 2
    h = c.get("/api/hourly").json()
    assert h[0]["in"] == 1 and h[0]["line"] == "door"
    assert c.get("/api/events").json()[0]["track_id"] == 1
    assert c.get("/api/summary").status_code == 404
    assert c.get("/api/heatmap/cam").status_code == 404
    assert c.get("/api/heatmap/.hidden").status_code == 400
