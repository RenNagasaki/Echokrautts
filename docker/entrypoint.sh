#!/usr/bin/env bash
# ============================================================================
#  Echokrautts container entrypoint.
#
#  Every image carries ONE engine (ECHOKRAUTTS_ENGINE) whose venv was installed
#  and verified by bootstrap.py --install-only at build time. What is left at
#  start: refuse what this image cannot serve, download the engine's weights
#  into the models volume, fetch the voice pack, serve. The engine specifics
#  live in src/container.py (run with the system python, stdlib only).
# ============================================================================
set -euo pipefail

HOST="${F5W_HOST:-0.0.0.0}"
PORT="${F5W_PORT:-8765}"
LOG_LEVEL="${UVICORN_LOG_LEVEL:-warning}"
SYSTEM_PYTHON=/usr/local/bin/python3
VENV_PYTHON=/opt/venv/bin/python

log() { printf '[entrypoint] %s\n' "$*"; }

container() { "$SYSTEM_PYTHON" -m src.container "$@"; }

# check must see the user's F5W_TTS_BACKEND, so it runs before the engine exports.
prepare() {
    container check
    local exports
    exports="$(container env)"
    eval "$exports"
}

download_models() {
    if [ "${ECHOKRAUTTS_SKIP_DOWNLOAD:-0}" = "1" ]; then
        log "model download skipped (ECHOKRAUTTS_SKIP_DOWNLOAD=1)"
        return
    fi
    container download
    # Voices. The samples volume starts out empty on every fresh deployment, and
    # without a single voice every /tts is a 404 — so the current voice pack is
    # fetched on first start. Skipped as soon as the volume holds audio, and
    # never fatal (set F5W_VOICEPACK_AUTO_DOWNLOAD=false to turn it off).
    log "ensuring voice samples in ${F5W_SAMPLES_DIR:-samples} …"
    "$VENV_PYTHON" -m src.voicepack || log "voice pack download failed — continuing"
}

case "${1:-serve}" in
    serve)
        prepare
        download_models
        log "starting server on ${HOST}:${PORT} (engine=${F5W_TTS_BACKEND}, version=${ECHOKRAUTTS_VERSION:-dev}, variant=${ECHOKRAUTTS_VARIANT:-?})"
        exec "$VENV_PYTHON" -m uvicorn src.server:create_app --factory \
            --host "$HOST" --port "$PORT" --log-level "$LOG_LEVEL"
        ;;
    download)
        # `docker compose run --rm echokrautts download` — pre-fill the volume
        # without starting the server.
        prepare
        download_models
        ;;
    *)
        # Anything else is run verbatim (bash, python -c …, pytest) with no
        # check and no download side effect, so the image stays debuggable.
        exec "$@"
        ;;
esac
