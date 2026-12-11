import json
from pathlib import Path

import pytest

from src import i18n
from src.config import Config, load_config, omnivoice_steps_reason, response_cache_reason, rocm_conv_reason


def _write_cfg(tmp_path: Path, **over) -> Path:
    data = {"host": "127.0.0.1", "port": 8765, **over}
    p = tmp_path / "config.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_defaults_when_no_file(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.port == 8765
    assert cfg.language == "de"
    assert cfg.languages["en"]["arch"] == "F5TTS_v1_Base"
    assert "de" in cfg.languages and "fr" in cfg.languages and "ja" in cfg.languages
    assert cfg.allowed_sample_ext == [".wav", ".flac", ".mp3"]


def test_language_override_via_cli(tmp_path):
    cfg = load_config(argv=["--language", "fr"], config_path=tmp_path / "x.json", env={})
    assert cfg.language == "fr"


def test_stream_chunk_size_default_and_coercion(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.stream_chunk_size == 20
    over = load_config(argv=[], config_path=tmp_path / "m.json", env={"F5W_STREAM_CHUNK_SIZE": "40"})
    assert over.stream_chunk_size == 40 and isinstance(over.stream_chunk_size, int)


def test_xtts_fp16_default_and_coercion(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.xtts_fp16 is False
    # ENV string coerces to bool.
    env_on = load_config(argv=[], config_path=tmp_path / "m.json", env={"F5W_XTTS_FP16": "true"})
    assert env_on.xtts_fp16 is True
    # CLI flag overrides.
    cli_on = load_config(argv=["--xtts-fp16", "1"], config_path=tmp_path / "m.json", env={})
    assert cli_on.xtts_fp16 is True


def test_transformers_constraint_default_excludes_5x(tmp_path):
    # XTTS needs isin_mps_friendly (gone in transformers 5.x); the default pin
    # must keep the resolve on the 4.x line.
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.transformers_constraint == "transformers>=4.57,<5"


def test_tts_backend_default_and_overrides(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.tts_backend == "f5"  # F5 stays the default
    cli = load_config(argv=["--tts-backend", "xtts"], config_path=tmp_path / "m.json", env={})
    assert cli.tts_backend == "xtts"
    envd = load_config(argv=[], config_path=tmp_path / "m.json", env={"F5W_TTS_BACKEND": "xtts"})
    assert envd.tts_backend == "xtts"


def test_languages_map_from_json(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(
        '{"languages": {"en": {"arch": "Custom"}}}', encoding="utf-8"
    )
    cfg = load_config(argv=[], config_path=p, env={})
    assert cfg.languages == {"en": {"arch": "Custom"}}


def test_json_is_base(tmp_path):
    path = _write_cfg(tmp_path, port=9000, api_key="abc")
    cfg = load_config(argv=[], config_path=path, env={})
    assert cfg.port == 9000
    assert cfg.api_key == "abc"


def test_env_overrides_json(tmp_path):
    path = _write_cfg(tmp_path, port=9000)
    cfg = load_config(argv=[], config_path=path, env={"F5W_PORT": "5555"})
    assert cfg.port == 5555


def test_cli_overrides_env_and_json(tmp_path):
    path = _write_cfg(tmp_path, port=9000)
    cfg = load_config(
        argv=["--port", "7777"], config_path=path, env={"F5W_PORT": "5555"}
    )
    assert cfg.port == 7777


def test_bool_and_list_coercion(tmp_path):
    path = _write_cfg(tmp_path)
    cfg = load_config(
        argv=[],
        config_path=path,
        env={
            "F5W_ASR_FOR_MISSING_REF_TEXT": "false",
            "F5W_ALLOWED_SAMPLE_EXT": ".wav,.ogg",
            "F5W_MAX_WORKERS": "3",
        },
    )
    assert cfg.asr_for_missing_ref_text is False
    assert cfg.allowed_sample_ext == [".wav", ".ogg"]
    assert cfg.max_workers == 3


def test_nullable_coercion(tmp_path):
    path = _write_cfg(tmp_path, api_key="x")
    cfg = load_config(argv=[], config_path=path, env={"F5W_API_KEY": "null"})
    assert cfg.api_key is None


def test_path_resolution_relative_and_absolute(tmp_path):
    cfg = Config(samples_dir="samples", models_dir=str(tmp_path / "abs"))
    assert cfg.samples_path.is_absolute()
    assert cfg.models_path == tmp_path / "abs"


def test_normalized_exts():
    cfg = Config(allowed_sample_ext=["WAV", ".Flac"])
    assert cfg.normalized_exts == {".wav", ".flac"}


def test_custom_model_path_under_models(tmp_path):
    cfg = Config(models_dir=str(tmp_path / "abs"))
    assert cfg.custom_model_path == tmp_path / "abs" / "echokraut_custom"


@pytest.fixture
def _english():
    before = i18n.active()
    i18n.set_language("en")
    yield
    i18n.set_language(before)


def test_omnivoice_defaults(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.omnivoice_steps == 16
    assert cfg.omnivoice_dtype == "float16"
    assert cfg.omnivoice_model == "k2-fsa/OmniVoice"
    assert cfg.omnivoice_install == {"packages": ["omnivoice==0.2.1"], "transformers": "transformers==5.25.1"}


def test_shipped_config_json_matches_the_omnivoice_defaults():
    cfg = load_config(argv=[], env={})
    defaults = Config()
    for name in ("omnivoice_model", "omnivoice_steps", "omnivoice_dtype", "omnivoice_install"):
        assert getattr(cfg, name) == getattr(defaults, name), name


def test_omnivoice_steps_from_cli_and_env_are_ints(tmp_path):
    cli = load_config(argv=["--omnivoice-steps", "8"], config_path=tmp_path / "m.json", env={})
    assert cli.omnivoice_steps == 8 and type(cli.omnivoice_steps) is int
    env = load_config(argv=[], config_path=tmp_path / "m.json", env={"F5W_OMNIVOICE_STEPS": "32"})
    assert env.omnivoice_steps == 32 and type(env.omnivoice_steps) is int


def test_omnivoice_dtype_override(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "m.json", env={"F5W_OMNIVOICE_DTYPE": "bfloat16"})
    assert cfg.omnivoice_dtype == "bfloat16"


def test_omnivoice_install_from_env_is_json(tmp_path):
    raw = '{"packages": ["omnivoice==0.3.0"], "transformers": "transformers==5.30.0"}'
    cfg = load_config(argv=[], config_path=tmp_path / "m.json", env={"F5W_OMNIVOICE_INSTALL": raw})
    assert cfg.omnivoice_install == {"packages": ["omnivoice==0.3.0"], "transformers": "transformers==5.30.0"}


def test_an_unparsable_omnivoice_steps_does_not_raise_at_load(tmp_path):
    cfg = load_config(argv=["--omnivoice-steps", "abc"], config_path=tmp_path / "m.json", env={})
    assert cfg.omnivoice_steps == "abc"
    assert omnivoice_steps_reason(cfg).key == "config.omnivoice_steps_invalid"


@pytest.mark.parametrize("value", [3, 65, "abc", 16.0, True, None])
def test_omnivoice_steps_reason_refuses(value, _english):
    reason = omnivoice_steps_reason(Config(omnivoice_steps=value))
    assert reason == f"omnivoice_steps must be a whole number from 4 to 64, got '{value}'. Choose 8, 16 or 32."


@pytest.mark.parametrize("value", [4, 16, 64])
def test_omnivoice_steps_reason_accepts(value):
    assert omnivoice_steps_reason(Config(omnivoice_steps=value)) is None


def test_rocm_conv_defaults_to_native_and_is_settable_by_env_and_cli(tmp_path):
    missing = tmp_path / "none.json"
    assert load_config([], config_path=missing, env={}).rocm_conv == "native"
    assert load_config([], config_path=missing, env={"F5W_ROCM_CONV": "miopen"}).rocm_conv == "miopen"
    assert load_config(["--rocm-conv", "miopen-benchmark"], config_path=missing, env={}).rocm_conv == "miopen-benchmark"


@pytest.mark.parametrize("mode", ["miopen", "miopen-benchmark", "native"])
def test_rocm_conv_reason_accepts_the_known_modes(mode):
    assert rocm_conv_reason(Config(rocm_conv=mode)) is None


@pytest.mark.parametrize("mode", ["", "Native", "fast"])
def test_rocm_conv_reason_names_the_bad_value_and_the_modes(mode):
    reason = rocm_conv_reason(Config(rocm_conv=mode))
    assert reason.key == "config.rocm_conv_invalid"
    assert f"'{mode}'" in str(reason) and "miopen, miopen-benchmark, native" in str(reason)


def test_response_cache_defaults(tmp_path):
    cfg = load_config(argv=[], config_path=tmp_path / "missing.json", env={})
    assert cfg.response_cache_minutes == 5.0
    assert cfg.response_cache_dir == "cache/tts"
    assert cfg.response_cache_sweep_minutes == 10.0
    assert cfg.response_cache_stale_days is None
    assert not hasattr(cfg, "response_cache_max_mb")


def test_response_cache_settings_from_env_and_cli(tmp_path):
    env = {"F5W_RESPONSE_CACHE_MINUTES": "-1", "F5W_RESPONSE_CACHE_STALE_DAYS": "auto"}
    argv = ["--response-cache-sweep-minutes", "2.5", "--response-cache-dir", str(tmp_path / "c")]
    cfg = load_config(argv=argv, config_path=tmp_path / "x.json", env=env)
    assert cfg.response_cache_minutes == -1.0
    assert cfg.response_cache_stale_days is None
    assert cfg.response_cache_sweep_minutes == 2.5
    assert cfg.response_cache_path == tmp_path / "c"
    cfg = load_config(argv=["--response-cache-stale-days", "5"], config_path=tmp_path / "x.json", env={})
    assert cfg.response_cache_stale_days == 5.0


def test_old_response_cache_max_mb_key_is_ignored(tmp_path):
    cfg = load_config(argv=[], config_path=_write_cfg(tmp_path, response_cache_max_mb=64), env={})
    assert cfg.response_cache_minutes == 5.0


def test_relative_response_cache_dir_resolves_under_the_wrapper_root():
    from src.config import WRAPPER_ROOT, resolve_response_cache_dir

    assert resolve_response_cache_dir(Config(response_cache_dir="x/y")) == WRAPPER_ROOT / "x" / "y"


@pytest.mark.parametrize("minutes", [0, 5, 0.5, -1])
def test_response_cache_reason_accepts(minutes):
    assert response_cache_reason(Config(response_cache_minutes=minutes)) is None
    assert response_cache_reason(Config(response_cache_stale_days=0)) is None


@pytest.mark.parametrize(
    "over, catalog_key",
    [
        ({"response_cache_minutes": -2}, "config.response_cache_minutes_invalid"),
        ({"response_cache_minutes": -0.5}, "config.response_cache_minutes_invalid"),
        ({"response_cache_minutes": float("nan")}, "config.response_cache_minutes_invalid"),
        ({"response_cache_minutes": float("inf")}, "config.response_cache_minutes_invalid"),
        ({"response_cache_minutes": True}, "config.response_cache_minutes_invalid"),
        ({"response_cache_sweep_minutes": 0}, "config.response_cache_sweep_invalid"),
        ({"response_cache_sweep_minutes": float("nan")}, "config.response_cache_sweep_invalid"),
        ({"response_cache_stale_days": -1}, "config.response_cache_stale_days_invalid"),
        ({"response_cache_stale_days": float("inf")}, "config.response_cache_stale_days_invalid"),
    ],
)
def test_response_cache_reason_refuses(over, catalog_key, _english):
    reason = response_cache_reason(Config(**over))
    assert getattr(reason, "key") == catalog_key
    assert str(next(iter(over.values()))) in reason
