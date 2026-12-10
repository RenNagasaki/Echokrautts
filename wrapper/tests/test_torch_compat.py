"""torch_compat: F5 and XTTS must import on AMD's native-Windows torch 2.9.1 build.

That build has no torch.distributed (encodec evaluates ReduceOp.SUM at import)
and the wrapper keeps torchcodec uninstalled (coqui refuses to import without it
on torch >= 2.9). Everything here runs on fakes: the test venv has no torch.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest

from src import torch_compat
from torch_fakes import add_cudnn, fresh_modules, hide_torch, install_torch, write_coqui  # noqa: F401

_ENCODEC_LIKE = "import torch\n\n\ndef all_reduce(tensor, op=torch.distributed.ReduceOp.SUM):\n    return op\n"


def _write_encodec_like(root):
    (root / "fake_encodec.py").write_text(_ENCODEC_LIKE, encoding="utf-8")


def test_encodec_default_arg_fails_without_prepare(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    _write_encodec_like(fresh_modules)
    with pytest.raises(AttributeError, match="ReduceOp"):
        importlib.import_module("fake_encodec")


def test_prepare_lets_the_encodec_default_arg_import(monkeypatch, fresh_modules):
    torch = install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    _write_encodec_like(fresh_modules)

    torch_compat.prepare()

    module = importlib.import_module("fake_encodec")
    assert module.all_reduce(None) is torch.distributed.ReduceOp.SUM
    assert torch.distributed.ReduceOp.SUM is not torch.distributed.ReduceOp.MAX
    assert torch.distributed.is_initialized() is False


def test_prepare_leaves_a_distributed_torch_alone(monkeypatch, fresh_modules):
    torch = install_torch(monkeypatch, "2.7.0+cu128", distributed=True)
    original = torch.distributed.ReduceOp
    original_init = torch.distributed.is_initialized

    torch_compat.prepare()

    assert torch.distributed.ReduceOp is original
    assert torch.distributed.is_initialized is original_init


def test_prepare_is_idempotent(monkeypatch, fresh_modules):
    torch = install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    torch_compat.prepare()
    stub = torch.distributed.ReduceOp
    torch_compat.prepare()
    assert torch.distributed.ReduceOp is stub


@pytest.mark.parametrize("version", ["2.7.0+cu128", "2.9.1+rocm7.2.1"])
def test_prepare_never_imports_coqui(monkeypatch, fresh_modules, version):
    install_torch(monkeypatch, version, distributed=version.startswith("2.7"))
    write_coqui(fresh_modules)

    torch_compat.prepare()

    assert "TTS" not in sys.modules


def test_without_torch_both_do_nothing(monkeypatch, fresh_modules):
    hide_torch(monkeypatch)
    write_coqui(fresh_modules)

    torch_compat.prepare()
    torch_compat.import_coqui()

    assert "TTS" not in sys.modules
    assert "torchcodec" not in sys.modules


def test_coqui_guard_blocks_the_import_on_2_9_without_torchcodec(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    write_coqui(fresh_modules)
    with pytest.raises(ImportError, match="torchcodec"):
        importlib.import_module("TTS")


def test_import_coqui_passes_the_guard_and_hides_the_placeholder_again(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    write_coqui(fresh_modules)

    torch_compat.import_coqui()

    assert sys.modules["TTS"].SAW_TORCHCODEC is True
    assert "torchcodec" not in sys.modules
    assert importlib.util.find_spec("torchcodec") is None


def test_import_coqui_removes_the_placeholder_when_coqui_fails(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    write_coqui(fresh_modules, tail='raise ImportError("coqui is broken")')

    with pytest.raises(ImportError, match="coqui is broken"):
        torch_compat.import_coqui()

    assert "torchcodec" not in sys.modules
    assert importlib.util.find_spec("torchcodec") is None


def test_import_coqui_recovers_from_a_cached_failed_guard(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    write_coqui(fresh_modules)
    with pytest.raises(ImportError):
        importlib.import_module("TTS")

    torch_compat.import_coqui()

    assert sys.modules["TTS"].SAW_TORCHCODEC is True


def test_import_coqui_sets_no_placeholder_below_2_9(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.7.0+cu128", distributed=True)
    write_coqui(fresh_modules)

    torch_compat.import_coqui()
    tts = importlib.import_module("TTS")

    assert tts.SAW_TORCHCODEC is False


def test_import_coqui_is_a_no_op_once_coqui_is_loaded(monkeypatch, fresh_modules):
    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    write_coqui(fresh_modules)
    torch_compat.import_coqui()
    loaded = sys.modules["TTS"]

    torch_compat.import_coqui()

    assert sys.modules["TTS"] is loaded
    assert "torchcodec" not in sys.modules


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2.9.1+rocm7.2.1", (2, 9)),
        ("2.10.0", (2, 10)),
        ("2.9.0a0+git1234", (2, 9)),
        ("2.7.0", (2, 7)),
        ("garbage", None),
        ("", None),
    ],
)
def test_torch_base_version(text, expected):
    assert torch_compat._torch_base_version(text) == expected


@pytest.mark.parametrize(
    "mode, enabled, benchmark",
    [("miopen", True, False), ("miopen-benchmark", True, True), ("native", False, False)],
)
def test_use_rocm_conv_sets_the_cudnn_flags(monkeypatch, mode, enabled, benchmark):
    cudnn = add_cudnn(install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False))
    cudnn.benchmark = not benchmark

    torch_compat.use_rocm_conv(mode)

    assert (cudnn.enabled, cudnn.benchmark) == (enabled, benchmark)


def test_use_rocm_conv_without_torch_does_nothing(monkeypatch):
    hide_torch(monkeypatch)
    torch_compat.use_rocm_conv("native")
