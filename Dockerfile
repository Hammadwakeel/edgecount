# EdgeCount for NVIDIA Jetson (JetPack 6 / L4T R36.x). Tested on Jetson Orin Nano 8 GB, L4T R36.3.
# The Ultralytics JetPack 6 image ships CUDA, TensorRT, a CUDA build of PyTorch and OpenCV for L4T.
ARG BASE=ultralytics/ultralytics:latest-jetson-jetpack6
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
