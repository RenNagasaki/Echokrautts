"""Let F5 and XTTS import on torch builds the engine libraries were not written for.

AMD's native-Windows ROCm wheels (``rocm_win``) ship torch 2.9.1, built without
``torch.distributed``. Two engine imports break on that build:

* **F5:** ``f5_tts.api`` imports vocos, which imports ``encodec`` 0.1.1. Its
  ``distrib.all_reduce`` has ``op=torch.distributed.ReduceOp.SUM`` as a default
  argument, evaluated at import. Without distributed there is no ``ReduceOp``.
  F5 uses the mel vocos and never instantiates encodec, so a stand-in is enough.
* **XTTS:** coqui-tts (since 0.27.4) refuses ``import TTS`` on torch >= 2.9 when
  torchcodec is not installed. The wrapper keeps torchcodec out on purpose (it
  needs FFmpeg; ``audio_compat`` decodes through soundfile instead).

:func:`prepare` runs first in every process that loads F5 or XTTS;
:func:`import_coqui` runs right before the first ``from TTS ...`` import. Both
change nothing on the CUDA/CPU installs (torch 2.7, distributed available).
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import re
import sys
import types

from . import audio_compat

_REDUCE_OPS = ("SUM", "AVG", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR", "PREMUL_SUM")


def _torch_base_version(text: str) -> tuple[int, int] | None:
    match = re.match(r"(\d+)\.(\d+)", str(text or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _import_torch():
    try:
        import torch  # noqa: PLC0415 - optional, absent in the test venv
    except Exception:  # noqa: BLE001 - any import failure means "nothing to adapt"
        return None
    return torch


def _stub_distributed(torch) -> None:
    dist = getattr(torch, "distributed", None)
    if dist is None or dist.is_available() or hasattr(dist, "ReduceOp"):
        return
    stub = type("ReduceOp", (), {name: f"ReduceOp.{name}" for name in _REDUCE_OPS})
    dist.ReduceOp = stub
    if not hasattr(dist, "is_initialized"):
        dist.is_initialized = lambda: False


def prepare() -> None:
    """Adapt torch for the engine libraries; idempotent, never imports one of them."""
    torch = _import_torch()
    if torch is None:
        return
    _stub_distributed(torch)
    audio_compat.ensure_native_audio_loading()


def use_rocm_conv(mode: str) -> None:
    """Choose who runs convolutions on AMD's native-Windows ROCm build (``rocm_win``).

    ``mode`` is one of ``config.ROCM_CONV_MODES``: ``miopen`` keeps torch's
    defaults, ``miopen-benchmark`` sets ``cudnn.benchmark``, ``native`` disables
    MIOpen so torch falls back to its own GEMM-based convolutions.
    """
    torch = _import_torch()
    if torch is None:
        return
    cudnn = torch.backends.cudnn
    cudnn.enabled = mode != "native"
    cudnn.benchmark = mode == "miopen-benchmark"


def import_coqui() -> None:
    """Import coqui's ``TTS`` package past its torchcodec guard, where that guard would refuse.

    The placeholder exists only while ``TTS/__init__`` runs. Afterwards every
    ``find_spec("torchcodec")`` answers None again, which transformers' ASR
    pipeline and ``audio_compat`` rely on. An ImportError from coqui propagates.
    """
    if "TTS" in sys.modules:
        return
    torch = _import_torch()
    if torch is None:
        return
    version = _torch_base_version(getattr(torch, "__version__", ""))
    if version is None or version < (2, 9) or importlib.util.find_spec("torchcodec") is not None:
        return
    placeholder = types.ModuleType("torchcodec")
    placeholder.__spec__ = importlib.machinery.ModuleSpec("torchcodec", None)
    sys.modules["torchcodec"] = placeholder
    try:
        utils = sys.modules.get("TTS.utils.import_utils")
        # A failed earlier import TTS left coqui's lru_cache holding False.
        if utils is not None and hasattr(utils, "is_torchcodec_available"):
            utils.is_torchcodec_available.cache_clear()
        importlib.import_module("TTS")
    finally:
        if sys.modules.get("torchcodec") is placeholder:
            del sys.modules["torchcodec"]
