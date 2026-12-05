"""Fake torch and coqui packages for the torch_compat tests (the test venv has no torch)."""

from __future__ import annotations

import sys
import textwrap
import types
from pathlib import Path

import pytest

# Copied from coqui-tts 0.28.0 TTS/__init__.py and TTS/utils/import_utils.py, trimmed to the
# guard: find_spec behind an lru_cache, ImportError on torch >= 2.9 without torchcodec.
_COQUI_IMPORT_UTILS = '''
import importlib.util
from functools import lru_cache

import torch


@lru_cache
def is_torchcodec_available():
    return importlib.util.find_spec("torchcodec") is not None


def is_torch_greater_or_equal(version):
    have = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    want = tuple(int(p) for p in version.split(".")[:2])
    return have >= want
'''

_COQUI_INIT = '''
import sys

from TTS.utils.import_utils import is_torch_greater_or_equal, is_torchcodec_available

SAW_TORCHCODEC = "torchcodec" in sys.modules

if is_torch_greater_or_equal("2.9") and not is_torchcodec_available():
    raise ImportError("From Pytorch 2.9, the torchcodec library is required (pip install coqui-tts[codec])")
{tail}
'''


def install_torch(monkeypatch, version: str, distributed: bool) -> types.ModuleType:
    """Put a fake ``torch`` with ``torch.distributed`` into ``sys.modules``.

    ``distributed=False`` mimics AMD's Windows build: ``is_available()`` is False
    and there is no ``ReduceOp``, as torch defines it when built without distributed.
    """
    torch = types.ModuleType("torch")
    torch.__version__ = version
    dist = types.ModuleType("torch.distributed")
    dist.is_available = lambda: distributed
    if distributed:

        class ReduceOp:
            SUM = "sum"
            MAX = "max"

        dist.ReduceOp = ReduceOp
        dist.is_initialized = lambda: False
    torch.distributed = dist
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    return torch


def add_cudnn(torch: types.ModuleType) -> types.SimpleNamespace:
    """Give a fake torch ``backends.cudnn`` with torch's defaults; returns it."""
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(enabled=True, benchmark=False))
    return torch.backends.cudnn


def hide_torch(monkeypatch) -> None:
    """Make ``import torch`` fail, whatever is installed."""
    monkeypatch.setitem(sys.modules, "torch", None)


def write_coqui(root: Path, tail: str = "", manage: bool = False) -> None:
    """Write a fake ``TTS`` package under ``root`` that carries coqui's import guard."""
    pkg = root / "TTS"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        textwrap.dedent(_COQUI_INIT).format(tail=textwrap.dedent(tail)), encoding="utf-8"
    )
    (pkg / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "utils" / "import_utils.py").write_text(
        textwrap.dedent(_COQUI_IMPORT_UTILS), encoding="utf-8"
    )
    if manage:
        (pkg / "utils" / "manage.py").write_text(
            textwrap.dedent(
                '''
                class ModelManager:
                    def __init__(self, output_prefix):
                        self.output_prefix = output_prefix

                    def download_model(self, name):
                        return self.output_prefix + "/" + name, None, None
                '''
            ),
            encoding="utf-8",
        )


FAKE_PREFIXES = ("TTS", "torchcodec", "fake_encodec")


def _drop(prefixes) -> None:
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


@pytest.fixture
def fresh_modules(monkeypatch, tmp_path):
    """A clean import state for fake coqui/encodec packages written under ``tmp_path``."""
    _drop(FAKE_PREFIXES)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    _drop(FAKE_PREFIXES)
