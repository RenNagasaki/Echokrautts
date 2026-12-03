#!/usr/bin/env bash
# ============================================================================
#  Echokrautts - One-Click-Starter (Linux / macOS) - OmniVoice-Backend
#  Startet den Wrapper mit dem OmniVoice-Backend: holt uv -> installiert beim
#  ersten Mal alles (Python, GPU-Erkennung, Abhaengigkeiten, Modelle) ->
#  serviert. Braucht eine NVIDIA-Grafikkarte (AMD/ROCm experimentell).
#  OmniVoice ist mehrsprachig (Sprache pro Request); optionale Argumente
#  (z.B. --language en oder --omnivoice-steps 8, 16 oder 32) werden durchgereicht.
#  Weniger Schritte = schneller, mehr Schritte = langsamer (Standard 16).
# ============================================================================
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$DIR/wrapper/bootstrap/install_linux.sh" --start --tts-backend omnivoice "$@"
