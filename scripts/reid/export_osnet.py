#!/usr/bin/env python3
"""OSNet-x0.25 checkpoint -> ONNX (static batch, 3x256x128, normalised RGB input) -> TensorRT FP16 engine.

Checks the engine against PyTorch on random crops (cosine similarity of the features) and records it.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.osnet import ARCHS, load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="models/reid/osnet_x0_25_msmt17.pt")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--arch", default="osnet_x0_25", choices=sorted(ARCHS))
ap.add_argument("--out", default="models/reid/osnet_x0_25_msmt17_b16_fp16.engine")
a = ap.parse_args()

m = ARCHS[a.arch]().eval()
ignored = load_checkpoint(m, a.weights)
print("loaded, ignored", ignored)
onnx = Path(a.out).with_suffix(".onnx")
x = torch.randn(a.batch, 3, 256, 128)
torch.onnx.export(m, x, str(onnx), input_names=["images"], output_names=["features"], opset_version=17)

import tensorrt as trt  # noqa: E402

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(net, logger)
if not parser.parse(onnx.read_bytes()):
    raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
cfg = builder.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
cfg.set_flag(trt.BuilderFlag.FP16)
t0 = time.time()
blob = builder.build_serialized_network(net, cfg)
Path(a.out).write_bytes(bytes(blob))
print(f"built {a.out} in {time.time() - t0:.0f} s")

# check against PyTorch (GPU) on random inputs
eng = trt.Runtime(logger).deserialize_cuda_engine(Path(a.out).read_bytes())
ctx = eng.create_execution_context()
xi = torch.randn(a.batch, 3, 256, 128, device="cuda")
yo = torch.empty(a.batch, 512, device="cuda")
ctx.set_tensor_address("images", int(xi.data_ptr()))
ctx.set_tensor_address("features", int(yo.data_ptr()))
s = torch.cuda.Stream()
ms = []
for _ in range(50):
    t = time.perf_counter()
    ctx.execute_async_v3(s.cuda_stream)
    s.synchronize()
    ms.append((time.perf_counter() - t) * 1e3)
with torch.no_grad():
    ref = m.cuda()(xi)
cos = torch.nn.functional.cosine_similarity(ref, yo).cpu().numpy()
res = {
    "engine": a.out, "batch": a.batch, "fp16": True, "ignored_keys": ignored,
    "latency_ms_p50": round(float(np.median(ms)), 3), "per_crop_ms": round(float(np.median(ms)) / a.batch, 3),
    "cosine_vs_pytorch_min": round(float(cos.min()), 5), "cosine_vs_pytorch_mean": round(float(cos.mean()), 5),
}  # fmt: skip
print(json.dumps(res))
Path("results/reid").mkdir(parents=True, exist_ok=True)
Path(f"results/reid/export_{Path(a.out).stem}.json").write_text(json.dumps(res, indent=2) + "\n")
