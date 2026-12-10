"""``src/container.py``: what the Docker entrypoint refuses, exports, downloads and links."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from src import container, i18n

REGISTRY = "ghcr.io/rennagasaki/echokrautts"


def _image(engine: str, variant: str, gpu_backend: str | None = None) -> dict:
    return {
        "engine": engine,
        "variant": variant,
        "gpu_backend": gpu_backend or variant,
        "runtime_gpu_backend": "auto" if variant == "cuda" else variant,
        "torch_index": f"https://download.pytorch.org/whl/{variant}",
        "torch": "2.7.0",
        "aliases": [],
    }


@pytest.fixture
def images_path(tmp_path: Path) -> Path:
    path = tmp_path / "images.json"
    path.write_text(json.dumps({
        "version": 1,
        "registry": REGISTRY,
        "images": [
            _image("omnivoice", "cuda"),
            _image("xtts", "rocm"),
            _image("xtts", "cuda"),
            _image("qwen-1.7b", "cuda"),
            _image("f5", "cuda"),
            _image("pocket", "cpu"),
            _image("moss", "cpu"),
        ],
    }), encoding="utf-8")
    return path


class Recorder:
    def __init__(self, codes: list[int] | None = None):
        self.calls: list[tuple[list[str], dict]] = []
        self.codes = list(codes or [])

    def __call__(self, cmd, env) -> int:
        self.calls.append((list(cmd), dict(env)))
        return self.codes.pop(0) if self.codes else 0


def _run(command: str, environ: dict, images_path: Path, backend: str = "cuda", runner=None):
    out, err = io.StringIO(), io.StringIO()
    runner = runner or Recorder()
    code = container.main(
        [command], environ=environ, runner=runner, detect=lambda config: backend,
        images_path=images_path, out=out, err=err,
    )
    return code, out.getvalue(), err.getvalue(), runner


def _env(engine: str, variant: str, **extra: str) -> dict:
    return {"ECHOKRAUTTS_ENGINE": engine, "ECHOKRAUTTS_VARIANT": variant, **extra}


# ------------------------------------------------------------------- check
def test_check_refuses_other_engine_with_full_tag_of_its_image(images_path):
    code, out, err, runner = _run("check", _env("pocket", "cpu", F5W_TTS_BACKEND="xtts"), images_path, "cpu")

    assert code == 2
    assert "ghcr.io/rennagasaki/echokrautts:latest-xtts-cuda" in err
    assert "F5W_TTS_BACKEND=xtts" in err
    assert "Pocket TTS (pocket)" in err
    assert runner.calls == []


def test_check_names_the_cpu_image_when_the_engine_has_only_that(images_path):
    code, _, err, _ = _run("check", _env("omnivoice", "cuda", F5W_TTS_BACKEND="pocket"), images_path)

    assert code == 2
    assert "ghcr.io/rennagasaki/echokrautts:latest-pocket-cpu" in err


def test_check_refuses_a_known_engine_no_image_carries(images_path):
    code, _, err, _ = _run("check", _env("pocket", "cpu", F5W_TTS_BACKEND="qwen-0.6b"), images_path, "cpu")

    assert code == 2
    assert "no published image carries it" in err
    assert ":latest-" not in err


def test_check_refuses_unknown_requested_engine_with_the_valid_ids(images_path):
    code, _, err, runner = _run("check", _env("pocket", "cpu", F5W_TTS_BACKEND="qwen"), images_path, "cpu")

    assert code == 2
    assert "F5W_TTS_BACKEND='qwen' is not a known engine" in err
    assert "f5, xtts, moss, pocket, qwen-0.6b, qwen-1.7b, omnivoice" in err
    assert runner.calls == []


def test_check_refuses_unknown_image_engine_with_the_valid_ids(images_path):
    code, _, err, _ = _run("check", _env("chatterbox", "cuda"), images_path)

    assert code == 2
    assert "ECHOKRAUTTS_ENGINE='chatterbox' does not name a known engine" in err
    assert "f5, xtts, moss, pocket, qwen-0.6b, qwen-1.7b, omnivoice" in err


def test_check_refuses_gpu_engine_on_cpu_in_english_with_gpus_hint(images_path):
    code, _, err, runner = _run(
        "check", _env("omnivoice", "cuda", F5W_LANGUAGE="de"), images_path, backend="cpu",
    )

    assert code == 2
    assert "OmniVoice needs an NVIDIA graphics card" in err
    assert "detected 'cpu'" in err
    assert "start it with --gpus all" in err
    assert runner.calls == []


def test_check_device_refusal_on_a_non_cuda_image_has_no_gpus_hint(images_path):
    code, _, err, _ = _run("check", _env("omnivoice", "rocm"), images_path, backend="cpu")

    assert code == 2
    assert "OmniVoice needs an NVIDIA graphics card" in err
    assert "--gpus" not in err


def test_check_refuses_pocket_in_japanese(images_path):
    code, _, err, runner = _run("check", _env("pocket", "cpu", F5W_LANGUAGE="ja"), images_path, "cpu")

    assert code == 2
    assert "Pocket TTS has no model for language 'ja'" in err
    assert runner.calls == []


def test_check_refuses_invalid_omnivoice_steps(images_path):
    code, _, err, _ = _run("check", _env("omnivoice", "cuda", F5W_OMNIVOICE_STEPS="3"), images_path)

    assert code == 2
    assert "omnivoice_steps must be a whole number from 4 to 64, got '3'" in err


def test_check_restores_the_active_message_language(images_path):
    i18n.set_language("fr")
    try:
        _run("check", _env("omnivoice", "cuda", F5W_LANGUAGE="de"), images_path, backend="cpu")
        assert i18n.active() == "fr"
    finally:
        i18n.set_language("en")


@pytest.mark.parametrize("environ, backend", [
    (_env("omnivoice", "cuda", F5W_TTS_BACKEND="omnivoice"), "cuda"),
    (_env("pocket", "cpu", F5W_LANGUAGE="de"), "cpu"),
    (_env("xtts", "cuda"), "cpu"),
])
def test_check_passes_what_the_image_can_serve(images_path, environ, backend):
    code, out, err, runner = _run("check", environ, images_path, backend)

    assert (code, out, err) == (0, "", "")
    assert runner.calls == []


def test_check_refuses_unknown_schema_version(tmp_path):
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"version": 2, "registry": REGISTRY, "images": []}), encoding="utf-8")

    code, _, err, _ = _run("check", _env("pocket", "cpu"), path, "cpu")

    assert code == 2
    assert "unsupported schema version 2, expected 1" in err


# --------------------------------------------------------------------- env
def test_env_exports_engine_and_runtime_env_for_omnivoice(images_path):
    code, out, _, _ = _run("env", _env("omnivoice", "cuda", F5W_TTS_BACKEND="omnivoice"), images_path)

    assert code == 0
    assert out == "export F5W_TTS_BACKEND=omnivoice\nexport USE_HUB_KERNELS=0\n"


def test_env_exports_only_the_engine_for_xtts(images_path):
    _, out, _, _ = _run("env", _env("xtts", "cuda"), images_path)

    assert out == "export F5W_TTS_BACKEND=xtts\n"


# ---------------------------------------------------------------- download
def test_download_f5_fetches_the_active_language_with_the_venv_python(images_path):
    code, _, _, runner = _run("download", _env("f5", "cuda", F5W_LANGUAGE="fr"), images_path)

    assert code == 0
    assert [cmd for cmd, _ in runner.calls] == [["/opt/venv/bin/python", "-m", "src.models", "--active-language"]]
    env = runner.calls[0][1]
    assert env["F5W_TTS_BACKEND"] == "f5"
    assert env["F5W_LANGUAGE"] == "fr"


def test_download_moss_runs_required_then_optional_onnx_module(images_path):
    code, _, _, runner = _run("download", _env("moss", "cpu"), images_path, "cpu")

    assert code == 0
    assert [cmd for cmd, _ in runner.calls] == [
        ["/opt/venv/bin/python", "-m", "src.moss_backend"],
        ["/opt/venv/bin/python", "-m", "src.moss_onnx_backend"],
    ]
    assert all(env["F5W_TTS_BACKEND"] == "moss" for _, env in runner.calls)


def test_download_child_env_carries_image_engine_and_runtime_env(images_path):
    _, _, _, runner = _run("download", _env("omnivoice", "cuda", F5W_TTS_BACKEND="f5"), images_path)

    env = runner.calls[0][1]
    assert runner.calls[0][0] == ["/opt/venv/bin/python", "-m", "src.omnivoice_backend"]
    assert (env["F5W_TTS_BACKEND"], env["USE_HUB_KERNELS"]) == ("omnivoice", "0")


def test_download_optional_failure_is_not_fatal(images_path):
    code, out, _, runner = _run("download", _env("moss", "cpu"), images_path, "cpu", Recorder([0, 1]))

    assert code == 0
    assert len(runner.calls) == 2
    assert "optional download src.moss_onnx_backend failed (exit 1)" in out


def test_download_required_failure_exits_non_zero_and_skips_optional(images_path):
    code, _, _, runner = _run("download", _env("moss", "cpu"), images_path, "cpu", Recorder([3]))

    assert code == 1
    assert [cmd[-1] for cmd, _ in runner.calls] == ["src.moss_backend"]


# -------------------------------------------------------------------- venv
@pytest.mark.parametrize("engine, variant, venv", [
    ("qwen-1.7b", "cuda", ".venv-qwen"),
    ("pocket", "cpu", ".venv"),
    ("omnivoice", "cuda", ".venv-omnivoice"),
])
def test_venv_names_the_engine_group_venv(images_path, engine, variant, venv):
    code, out, _, _ = _run("venv", _env(engine, variant), images_path)

    assert code == 0
    assert out == f"{container.WRAPPER_ROOT / venv}\n"


def test_venv_refuses_a_variant_the_engine_is_not_published_for(images_path):
    code, _, err, _ = _run("venv", _env("pocket", "cuda"), images_path)

    assert code == 2
    assert "no image for engine pocket on variant 'cuda'" in err
