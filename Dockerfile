# syntax=docker/dockerfile:1
# ============================================================================
#  Echokrautts - container image, ONE engine per image.
#
#  The engine and the hardware variant are build args; docker/images.json is
#  the matrix the workflows build (docker/matrix.py turns it into tags):
#    --build-arg ENGINE=omnivoice --build-arg VARIANT=cuda \
#    --build-arg GPU_BACKEND=cuda --build-arg RUNTIME_GPU_BACKEND=auto \
#    --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
#
#  The builder runs the SAME install as a native machine:
#  `bootstrap.py --install-only` with a forced gpu backend (no GPU is needed
#  to build). The runtime stage copies only that engine's venv and the
#  interpreter it links to, then `bootstrap.py --verify-only` proves the copy.
#  There is no nvidia/cuda base image: the cu128/rocm torch wheels bundle their
#  runtime, the driver comes from the host.
#
#  Model weights are NOT baked in (non-commercial licenses: F5 CC-BY-NC-4.0,
#  XTTS-v2 CPML, ...). The entrypoint downloads the engine's weights on first
#  start into the /data/models volume.
# ============================================================================

ARG PYTHON_VERSION=3.11
ARG UV_VERSION=0.12.5

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ------------------------------------------------------------------ builder
FROM python:${PYTHON_VERSION}-slim AS builder

ARG ENGINE=omnivoice
ARG VARIANT=cuda
ARG GPU_BACKEND=cuda
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.7.0
ARG TORCHAUDIO_VERSION=2.7.0

# A compiler for sdists without wheels; it stays in this stage.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
# The venv links to the uv-managed interpreter, so it lives at a path the
# runtime stage copies unchanged.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app/wrapper
COPY wrapper/pyproject.toml ./pyproject.toml
COPY wrapper/config.json ./config.json
COPY wrapper/src ./src
COPY wrapper/bootstrap ./bootstrap
COPY docker/images.json /app/docker/images.json

RUN --mount=type=cache,target=/root/.cache/uv \
    F5W_TTS_BACKEND="${ENGINE}" \
    F5W_GPU_BACKEND="${GPU_BACKEND}" \
    F5W_TORCH_VERSION="${TORCH_VERSION}" \
    F5W_TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION}" \
    F5W_TORCH_INDEX_OVERRIDE="${TORCH_INDEX_URL}" \
    python bootstrap/bootstrap.py --install-only

RUN mkdir /export \
    && venv="$(ECHOKRAUTTS_ENGINE="${ENGINE}" ECHOKRAUTTS_VARIANT="${VARIANT}" python -m src.container venv)" \
    && cp -a "$venv" /export/

# ------------------------------------------------------------------ runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG ENGINE=omnivoice
ARG VARIANT=cuda
ARG GPU_BACKEND=cuda
ARG RUNTIME_GPU_BACKEND=auto
ARG TORCH_VERSION=2.7.0
ARG TORCHAUDIO_VERSION=2.7.0
ARG ECHOKRAUTTS_VERSION=dev

LABEL org.opencontainers.image.title="Echokrautts (${ENGINE}, ${VARIANT})" \
      org.opencontainers.image.description="Streaming voice-cloning TTS wrapper with an HTTP API - engine ${ENGINE}, ${VARIANT}" \
      org.opencontainers.image.source="https://github.com/RenNagasaki/Echokrautts" \
      org.opencontainers.image.licenses="AGPL-3.0" \
      org.opencontainers.image.version="${ECHOKRAUTTS_VERSION}"

# libsndfile1: soundfile backend for torchaudio.load (no FFmpeg). curl: HEALTHCHECK.
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/uv-python /opt/uv-python
COPY --from=builder /export/ /app/wrapper/

WORKDIR /app/wrapper
COPY wrapper/src ./src
COPY wrapper/bootstrap ./bootstrap
COPY wrapper/config.json ./config.json
COPY docker/images.json /app/docker/images.json
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENV ECHOKRAUTTS_ENGINE=${ENGINE} \
    ECHOKRAUTTS_VARIANT=${VARIANT}

RUN ln -s "$(/usr/local/bin/python3 -m src.container venv)" /opt/venv

# Runtime gpu backend differs from the build one on cuda: "auto" lets the
# injected nvidia-smi decide and degrades gracefully without --gpus.
ENV PATH="/opt/venv/bin:$PATH" \
    F5W_TTS_BACKEND=${ENGINE} \
    F5W_GPU_BACKEND=${RUNTIME_GPU_BACKEND} \
    F5W_SAMPLES_DIR=/data/samples \
    F5W_MODELS_DIR=/data/models \
    F5W_RESPONSE_CACHE_DIR=/data/cache/tts \
    F5W_HOST=0.0.0.0 \
    F5W_PORT=8765 \
    F5W_LANGUAGE=de \
    TTS_HOME=/data/models \
    COQUI_TOS_AGREED=1 \
    ECHOKRAUTTS_VERSION=${ECHOKRAUTTS_VERSION} \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

# Without the build torch versions every rocm image would be checked against
# the 2.7.0 default of config.json.
RUN F5W_GPU_BACKEND="${GPU_BACKEND}" \
    F5W_TORCH_VERSION="${TORCH_VERSION}" \
    F5W_TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION}" \
    /opt/venv/bin/python /app/wrapper/bootstrap/bootstrap.py --verify-only \
    && test ! -e /app/wrapper/.state \
    && mkdir -p /data/samples /data/models /data/cache

VOLUME ["/data/samples", "/data/models", "/data/cache"]

EXPOSE 8765

# Weights download on first start (up to several GB).
HEALTHCHECK --interval=30s --timeout=5s --start-period=45m --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${F5W_PORT}/health" || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["serve"]
