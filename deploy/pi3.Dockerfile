# syntax=docker/dockerfile:1
ARG ARM_BASE=python:3.14-slim-trixie
FROM --platform=linux/amd64 tonistiigi/binfmt@sha256:465d3fdd28d0f2b871ba4b4ec98bd183292e96167f00d9fd40bd249f8632d705 AS emulator

FROM --platform=$BUILDPLATFORM debian:trixie-slim AS arm-files
ARG ARM_PYTHON=/usr/local/bin/python
RUN dpkg --add-architecture arm64 \
    && apt-get update -qq \
    && cd /tmp \
    && apt-get download libgomp1:arm64 \
    && dpkg-deb -x libgomp1_*_arm64.deb /arm-libs \
    && mkdir -p /empty/inspect /python \
    && ln -s "$ARM_PYTHON" /python/pi3-python

FROM ${ARM_BASE}
USER root
COPY --from=emulator /usr/bin/qemu-aarch64 /usr/local/bin/qemu-aarch64
COPY --from=arm-files /arm-libs/usr/lib/aarch64-linux-gnu/libgomp.so.1* /usr/lib/aarch64-linux-gnu/
COPY --from=arm-files /python/ /opt/
COPY --from=arm-files --chown=1000:1000 /empty/inspect/ /var/lib/inspect/

ENV HOME=/tmp \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH=/app/src:/app/backend

COPY requirements.txt /app/requirements.txt
COPY deploy/pi3-requirements.txt /app/deploy/pi3-requirements.txt
# The bundled binfmt build preserves argv[0]. Pass the guest executable path twice.
RUN ["/usr/local/bin/qemu-aarch64", "/opt/pi3-python", "/opt/pi3-python", "-m", "pip", "install", "--no-cache-dir", "--no-compile", "--only-binary=:all:", "-c", "/app/requirements.txt", "--extra-index-url", "https://download.pytorch.org/whl/cpu", "torch==2.11.0+cpu", "torchvision==0.26.0+cpu"]
RUN ["/usr/local/bin/qemu-aarch64", "/opt/pi3-python", "/opt/pi3-python", "-m", "pip", "install", "--no-cache-dir", "--no-compile", "--only-binary=:all:", "-c", "/app/requirements.txt", "-r", "/app/deploy/pi3-requirements.txt"]

WORKDIR /app
COPY src/ ./src/
COPY backend/inspect_api/ ./backend/inspect_api/
COPY deploy/pi3.yaml ./deploy/pi3.yaml

EXPOSE 8000
ENV USER=inspect
USER 1000:1000
ENTRYPOINT ["/usr/local/bin/qemu-aarch64", "-cpu", "cortex-a53", "/opt/pi3-python", "/opt/pi3-python"]
CMD ["-m", "uvicorn", "inspect_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
