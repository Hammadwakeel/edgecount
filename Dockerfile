# EdgeCount for NVIDIA Jetson (JetPack 6). Tested on Jetson Orin Nano 8 GB, L4T R36.3 (JetPack 6.0).
#
# Base image choice: ultralytics/ultralytics:latest-jetson-jetpack6 is built on l4t-jetpack r36.4
# (CUDA 12.6, torch 2.10, TensorRT 10.7) and FAILS on an L4T R36.3 host with
# "CUDA error: device kernel image is invalid". 8.3.49 is the last tag built on l4t-jetpack r36.3.0
# (CUDA 12.2, TensorRT 8.6.2, torch 2.3.0, onnxruntime-gpu 1.18), which matches JetPack 6.0.
# On a JetPack 6.1/6.2 (L4T R36.4) device use: --build-arg BASE=ultralytics/ultralytics:latest-jetson-jetpack6
ARG BASE=ultralytics/ultralytics:8.3.49-jetson-jetpack6
FROM ${BASE}

WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn pyyaml
COPY pyproject.toml README.md LICENSE ./
COPY edgecount ./edgecount
COPY scripts ./scripts
COPY configs ./configs
RUN pip install --no-cache-dir --no-deps .

EXPOSE 8080
ENTRYPOINT ["edgecount"]
CMD ["--help"]
