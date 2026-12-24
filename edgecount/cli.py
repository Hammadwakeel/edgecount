"""Command line: ``edgecount run --config cfg.yaml`` and ``edgecount serve --dir runs/x``."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def _device_label() -> str:
    try:
        with open("/proc/device-tree/model") as fh:
            return fh.read().strip("\x00 \n")
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="edgecount", description="Real-time people counting on NVIDIA Jetson")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process the sources in a config file")
    r.add_argument("--config", required=True)
    r.add_argument("--weights", help="override model.weights (.pt / .onnx / .engine)")
    r.add_argument("--output", help="override output.dir")
    r.add_argument("--max-frames", type=int, default=None, help="stop each source after N frames")
    r.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    r.add_argument("--no-timings", action="store_true", help="do not write per-frame timings CSV")
    r.add_argument("-v", "--verbose", action="store_true")

    s = sub.add_parser("serve", help="REST API + dashboard over a run's output directory")
    s.add_argument("--dir", required=True, help="output directory of a (live or finished) run")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)

    sub.add_parser("check", help="print config/environment diagnostics").add_argument("--config")

    m = sub.add_parser("live", help="multi-camera live service: NVDEC decode, batched TensorRT, API + dashboard")
    m.add_argument("--config", required=True)
    m.add_argument("--max-seconds", type=float, default=None, help="stop after N seconds (benchmarks, soak tests)")
    m.add_argument("--files", action="store_true", help="file sources: process every frame as fast as possible")
    m.add_argument("--record", default=None, help="write a mosaic MP4 of all cameras to this path")
    m.add_argument("--no-api", action="store_true")

    a = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(a, "verbose", False) else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if a.cmd == "run":
        from .config import load_config
        from .pipeline import run

        ov: dict = {}
        if a.weights:
            ov["model"] = {"weights": a.weights}
        out = {}
        if a.output:
            out["dir"] = a.output
        if a.no_video:
            out["save_video"] = False
        if out:
            ov["output"] = out
        cfg = load_config(a.config, ov)
        summary = run(cfg, max_frames=a.max_frames, record_timings=not a.no_timings, device_label=_device_label())
        brief = {k: summary[k] for k in ("aggregate_fps", "errors")}
        brief["sources"] = [
            {k: s[k] for k in ("source", "frames", "fps", "e2e_ms_p50", "e2e_ms_p95", "lines")}
            for s in summary["sources"]
        ]
        print(json.dumps(brief, indent=2))
        return 1 if summary["errors"] else 0

    if a.cmd == "live":
        from dataclasses import replace

        from .multicam import MultiCamService, load_multicam

        cfg = load_multicam(a.config)
        if a.record:
            cfg = replace(cfg, record=a.record)
        svc = MultiCamService(cfg, max_seconds=a.max_seconds, file_mode=a.files)
        server = None
        if not a.no_api:
            from .live_api import serve_in_thread

            server = serve_in_thread(svc, port=cfg.api_port)
        try:
            st = svc.run()
        except KeyboardInterrupt:
            svc.stop.set()
            st = svc.state()
        if server is not None:
            server.should_exit = True
        print(json.dumps(st, indent=2))
        return 0

    if a.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(a.dir), host=a.host, port=a.port, log_level="info")
        return 0

    if a.cmd == "check":
        info = {"device": _device_label()}
        try:
            import cv2

            info["opencv"] = cv2.__version__
            from .source import gstreamer_available

            info["opencv_gstreamer"] = gstreamer_available()
        except ImportError:
            info["opencv"] = None
        try:
            import torch

            info["torch"] = torch.__version__
            info["cuda"] = torch.cuda.is_available()
        except ImportError:
            info["torch"] = None
        try:
            import tensorrt

            info["tensorrt"] = tensorrt.__version__
        except ImportError:
            info["tensorrt"] = None
        try:
            import ultralytics

            info["ultralytics"] = ultralytics.__version__
        except ImportError:
            info["ultralytics"] = None
        if a.config:
            from .config import load_config

            cfg = load_config(a.config)
            info["sources"] = [s.name for s in cfg.sources]
        print(json.dumps(info, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
