"""The engine registry (`src/engines.py`) — the one list of engines this build runs."""

from pathlib import Path

import pytest

from src import engines
from src.engine import KNOWN_BACKENDS

SRC = Path(__file__).resolve().parent.parent / "src"


def test_engine_module_reexports_the_registry():
    assert KNOWN_BACKENDS == engines.KNOWN_BACKENDS == tuple(engines.ENGINES)


@pytest.mark.parametrize("spec", list(engines.ENGINES.values()), ids=lambda s: s.id)
def test_every_engine_names_an_existing_download_module(spec):
    """The bootstrap runs `python -m <model_module>`; a typo there only shows up
    on a user's machine, mid-install."""
    package, _, module = spec.model_module.partition(".")
    assert package == "src"
    assert (SRC / f"{module}.py").is_file(), spec.model_module


def test_spec_ids_match_their_keys():
    assert all(key == spec.id for key, spec in engines.ENGINES.items())


def test_per_language_engines():
    """F5 (finetunes) and Pocket load one model per language; the others are multilingual."""
    assert [s.id for s in engines.ENGINES.values() if s.per_language] == ["f5", "pocket"]


def test_spec_for_rejects_an_unknown_engine_with_the_valid_names():
    with pytest.raises(ValueError) as err:
        engines.spec_for("xtts2")
    message = str(err.value)
    assert "'xtts2'" in message
    for known in KNOWN_BACKENDS:
        assert known in message


def test_registry_is_importable_without_torch():
    """The bootstrap imports it before any venv exists."""
    source = (SRC / "engines.py").read_text(encoding="utf-8")
    for heavy in ("import torch", "import transformers", "import numpy"):
        assert heavy not in source


def test_omnivoice_spec():
    spec = engines.spec_for("omnivoice")
    assert (spec.name, spec.group, spec.model_module) == ("OmniVoice", "omnivoice", "src.omnivoice_backend")
    assert spec.gpu_backends == ("cuda", "rocm", "rocm_win")
    assert not spec.per_language
    assert spec.model_variant == ()
    assert engines.GROUPS == ("classic", "qwen", "omnivoice", "cpu")


def test_omnivoice_is_gpu_only():
    spec = engines.spec_for("omnivoice")
    assert engines.unsupported_device_reason(spec, "cuda") is None
    for backend in ("cpu", "directml", "xpu"):
        assert "OmniVoice" in engines.unsupported_device_reason(spec, backend)


def _engines_json() -> dict:
    import json

    path = SRC.parent.parent / "engines.json"
    if not path.is_file():
        pytest.skip("engines.json is only present in a full checkout")
    return json.loads(path.read_text(encoding="utf-8"))


def test_engines_json_keeps_schema_version_1():
    """The plugin drops any other version and falls back to its embedded copy."""
    assert _engines_json()["version"] == 1


def test_engines_json_lists_the_best_engine_first():
    """Entry order is the plugin's dropdown order, best first."""
    qualities = [e["quality"] for e in _engines_json()["engines"]]
    assert qualities == sorted(qualities, reverse=True)


def test_engines_json_omnivoice_entry():
    entries = _engines_json()["engines"]
    first = entries[0]
    assert first["id"] == "omnivoice"
    assert {k: first[k] for k in ("name", "quality", "hardware", "vramGb", "load", "minVersion")} == {
        "name": "OmniVoice", "quality": 5, "hardware": "gpu", "vramGb": 4, "load": "high", "minVersion": "0.0.3.0",
    }
    assert "NVIDIA" in first["description"]
    qwen_small = next(e for e in entries if e["id"] == "qwen-0.6b")
    assert "Closest" not in qwen_small["description"]


@pytest.mark.parametrize("engine_id, backend, group", [
    ("pocket", "rocm_win", "cpu"),
    ("pocket", "cuda", "classic"),
    ("pocket", "cpu", "classic"),
    ("f5", "rocm_win", "classic"),
    ("qwen-0.6b", "rocm_win", "qwen"),
])
def test_group_for_moves_only_pocket_on_rocm_win(engine_id, backend, group):
    assert engines.group_for(engines.spec_for(engine_id), backend) == group


def test_engines_in_follows_the_backend():
    assert [s.id for s in engines.engines_in("cpu", "rocm_win")] == ["pocket"]
    assert [s.id for s in engines.engines_in("classic", "rocm_win")] == ["f5", "xtts", "moss"]
    assert [s.id for s in engines.engines_in("classic", "cuda")] == ["f5", "xtts", "moss", "pocket"]
    assert engines.engines_in("cpu", "cuda") == []


def test_runtime_env_only_omnivoice_turns_hub_kernels_off():
    envs = {spec.id: dict(spec.runtime_env) for spec in engines.ENGINES.values() if spec.runtime_env}
    assert envs == {"omnivoice": {"USE_HUB_KERNELS": "0"}}


def test_specs_stay_hashable():
    assert len({hash(spec) for spec in engines.ENGINES.values()}) == len(engines.ENGINES)


@pytest.fixture
def _english():
    from src import i18n

    before = i18n.active()
    i18n.set_language("en")
    yield
    i18n.set_language(before)


@pytest.mark.parametrize("engine_id, backend, overrides, catalog_key", [
    ("qwen-0.6b", "cpu", {}, "boot.unsupported_device"),
    ("omnivoice", "directml", {}, "boot.unsupported_device"),
    ("omnivoice", "cpu", {"omnivoice_steps": 3}, "boot.unsupported_device"),
    ("pocket", "cpu", {"language": "ja"}, "boot.unsupported_language"),
    ("omnivoice", "cuda", {"omnivoice_steps": 3}, "config.omnivoice_steps_invalid"),
    ("f5", "rocm_win", {"rocm_conv": "fast"}, "config.rocm_conv_invalid"),
])
def test_install_refusal_names_the_first_rule_that_fails(engine_id, backend, overrides, catalog_key, _english):
    from src.config import Config

    reason = engines.install_refusal(engines.spec_for(engine_id), backend, Config(**overrides))
    assert reason.key == catalog_key


@pytest.mark.parametrize("engine_id, backend, overrides", [
    ("qwen-1.7b", "cuda", {}),
    ("omnivoice", "rocm", {"omnivoice_steps": 64}),
    ("pocket", "cpu", {"language": "de"}),
    ("f5", "cuda", {"rocm_conv": "fast"}),
    ("xtts", "cpu", {"omnivoice_steps": 3}),
])
def test_install_refusal_lets_a_valid_install_through(engine_id, backend, overrides):
    from src.config import Config

    assert engines.install_refusal(engines.spec_for(engine_id), backend, Config(**overrides)) is None
