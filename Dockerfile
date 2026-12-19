# EdgeCount for NVIDIA Jetson (JetPack 6). Tested on Jetson Orin Nano 8 GB, L4T R36.3 (JetPack 6.0).
#
# Base image choice: ultralytics/ultralytics:latest-jetson-jetpack6 is built on l4t-jetpack r36.4
# (CUDA 12.6, torch 2.10, TensorRT 10.7) and FAILS on an L4T R36.3 host with
# "CUDA error: device kernel image is invalid". 8.3.49 is the last tag built on l4t-jetpack r36.3.0
# (CUDA 12.2, TensorRT 8.6.2, torch 2.3.0, onnxruntime-gpu 1.18), which matches JetPack 6.0.
# On a JetPack 6.1/6.2 (L4T R36.4) device use: --build-arg BASE=ultralytics/ultralytics:latest-jetson-jetpack6
ARG BASE=ultralytics/ultralytics:8.3.49-jetson-jetpack6@sha256:bf0e85dc94d4a40471d5da384f4754a2fe2b0a3abba1153e6415ae785e4ee9da
FROM ${BASE}

WORKDIR /app
# ffmpeg: H.264 encoding of the annotated video (the base image has none).
# Note: the base image's pip OpenCV has no GStreamer, so RTSP uses OpenCV's FFmpeg backend there.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir fastapi==0.162.5 uvicorn==0.54.0 pyyaml==6.0.2 onnxslim==0.1.101 lapx==0.13.1
# Stop Ultralytics from pip-installing packages at runtime: it would install CPU 'onnxruntime' over
# the image's onnxruntime-gpu (different dist name) and break the GPU ONNX backend.
ENV YOLO_AUTOINSTALL=false
COPY pyproject.toml README.md LICENSE ./
COPY edgecount ./edgecount
COPY scripts ./scripts
COPY configs ./configs
RUN pip install --no-cache-dir --no-deps .

EXPOSE 8080
ENTRYPOINT ["edgecount"]
CMD ["--help"]
