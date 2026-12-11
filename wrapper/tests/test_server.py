import json
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_engine
from src import server as server_module
from src.server import create_app


@pytest.fixture
def client(config):
    engine = make_engine(config)
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend"] == "cpu"
    assert body["language"] == "de"
    assert body["tts_backend"] == "f5"
    assert body["xtts_fp16"] is False  # default off, f5 backend, cpu device
    assert body["workers"] >= 1


def test_tts_language_match_ok(client):
    r = client.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "language": "de"})
    assert r.status_code == 200


def test_tts_f5_ignores_request_language(config):
    # F5 loads one finetune per process → a mismatched request language is not
    # rejected; it's ignored and the loaded (startup) model is used regardless.
    engine = make_engine(config)  # default tts_backend="f5"
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "language": "en"})
        assert r.status_code == 200
    # The worker (bound to the loaded model) is invoked with the startup language.
    assert engine._workers[0].languages == ["de"]


def test_tts_xtts_accepts_per_request_language(config):
    # XTTS is multilingual in one model → a per-request language is honored
    # (no reload) and forwarded to the worker verbatim.
    config.tts_backend = "xtts"
    engine = make_engine(config)
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hello.", "language": "en"})
        assert r.status_code == 200
    assert engine._workers[0].languages == ["en"]


def test_tts_xtts_omitted_language_uses_startup(config):
    config.tts_backend = "xtts"
    engine = make_engine(config)
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo."})
        assert r.status_code == 200
    # Falls back to the active/startup language (de).
    assert engine._workers[0].languages == ["de"]


def test_tts_xtts_unsupported_language_rejected(config):
    config.tts_backend = "xtts"
    engine = make_engine(config)
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "x", "language": "xx"})
        assert r.status_code == 400
        assert "not supported" in r.json()["detail"]


def test_samples_list(client):
    r = client.get("/samples")
    assert r.status_code == 200
    assert r.json() == {"samples": ["anna_de.wav"]}


def test_samples_details(client):
    r = client.get("/samples", params={"details": "true"})
    assert r.status_code == 200
    entry = r.json()["samples"][0]
    assert entry["name"] == "anna_de.wav"
    assert "has_ref_text" in entry and "bytes" in entry


def test_tts_streams_pcm_with_headers(client):
    r = client.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo. Welt."})
    assert r.status_code == 200
    assert r.headers["x-sample-rate"] == "24000"
    assert r.headers["x-channels"] == "1"
    assert r.headers["x-sample-format"] == "pcm_s16le"
    job_id = r.headers["x-job-id"]
    assert len(r.content) > 0
    assert len(r.content) % 2 == 0  # 16-bit samples
    # Job is queryable and finished.
    js = client.get(f"/jobs/{job_id}")
    assert js.status_code == 200
    assert js.json()["state"] == "done"


def test_tts_invalid_sample(client):
    r = client.post("/tts", json={"sample": "../escape.wav", "text": "x"})
    assert r.status_code == 400


def test_tts_missing_sample(client):
    r = client.post("/tts", json={"sample": "ghost.wav", "text": "x"})
    assert r.status_code == 404


def test_cancel_unknown_job(client):
    r = client.post("/cancel/does-not-exist")
    assert r.status_code == 404


def test_jobs_unknown(client):
    r = client.get("/jobs/nope")
    assert r.status_code == 404


def test_api_key_enforced(config):
    config.api_key = "secret"
    engine = make_engine(config)
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        # Missing key → 401 on a protected route.
        assert c.get("/samples").status_code == 401
        # Health stays open (no auth dependency).
        assert c.get("/health").status_code == 200
        # Correct key → ok.
        ok = c.get("/samples", headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


# ------------------------------------------------------------- wav + web UI
def test_tts_wav_format_returns_a_playable_file(client):
    import io
    import wave

    r = client.post(
        "/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "format": "wav"}
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    with wave.open(io.BytesIO(r.content)) as fh:
        assert fh.getnchannels() == 1
        assert fh.getsampwidth() == 2
        assert fh.getnframes() > 0


def test_tts_wav_carries_the_same_metadata_headers(client):
    r = client.post(
        "/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "format": "wav"}
    )
    assert r.headers["X-Job-Id"]
    assert r.headers["X-Sample-Rate"] == "24000"


def test_tts_defaults_to_raw_pcm(client):
    r = client.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo."})
    assert r.headers["content-type"].startswith("audio/pcm")
    assert not r.content.startswith(b"RIFF")


def test_tts_wav_holds_the_same_audio_as_the_pcm_stream(client):
    body = {"sample": "anna_de.wav", "text": "Hallo."}
    pcm = client.post("/tts", json=body).content
    blob = client.post("/tts", json=dict(body, format="wav")).content
    assert blob[44:] == pcm  # header prepended, payload untouched


def test_unknown_format_is_a_400(client):
    r = client.post(
        "/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "format": "mp3"}
    )
    assert r.status_code == 400
    assert "format" in r.json()["detail"]


def test_languages_locked_for_f5(client):
    # F5 loads one finetune per process → the UI must grey the selector out.
    body = client.get("/languages").json()
    assert body["locked"] is True
    assert body["options"] == ["de"]
    assert body["active"] == "de"


def test_languages_open_for_xtts(config):
    config.tts_backend = "xtts"
    app = create_app(config=config, engine=make_engine(config))
    with TestClient(app) as c:
        body = c.get("/languages").json()
    assert body["locked"] is False
    assert body["active"] == "de"
    assert "en" in body["options"] and "ja" in body["options"]
    assert body["options"] == sorted(body["options"])


def test_ui_is_served_and_needs_no_api_key(config):
    # You must be able to load the page in order to type the key into it.
    config.api_key = "secret"
    app = create_app(config=config, engine=make_engine(config))
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert "Echokrautts" in r.text
        # …while the endpoints it calls stay protected.
        assert c.get("/samples").status_code == 401


# ---------------------------------------------------------------- rate limit
def test_rate_limit_off_by_default(client):
    for _ in range(5):
        r = client.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo."})
        assert r.status_code == 200
    assert client.get("/health").json()["rate_limit"] == {"enabled": False}


def test_global_rate_limit_returns_429_with_retry_after(config):
    config.rate_limit_per_hour = 2
    app = create_app(config=config, engine=make_engine(config))
    with TestClient(app) as c:
        body = {"sample": "anna_de.wav", "text": "Hallo."}
        assert c.post("/tts", json=body).status_code == 200
        assert c.post("/tts", json=body).status_code == 200
        r = c.post("/tts", json=body)
        assert r.status_code == 429
        assert int(r.headers["Retry-After"]) > 0
        assert "rate limit" in r.json()["detail"]


def test_rate_limit_does_not_touch_other_endpoints(config):
    # The limit protects GPU time, so browsing voices must stay possible even
    # once /tts is exhausted — otherwise the web UI locks itself out.
    config.rate_limit_per_hour = 1
    app = create_app(config=config, engine=make_engine(config))
    with TestClient(app) as c:
        body = {"sample": "anna_de.wav", "text": "Hallo."}
        assert c.post("/tts", json=body).status_code == 200
        assert c.post("/tts", json=body).status_code == 429
        assert c.get("/samples").status_code == 200
        assert c.get("/languages").status_code == 200
        assert c.get("/health").status_code == 200
        assert c.get("/").status_code == 200


def test_health_reports_rate_limit_usage(config):
    config.rate_limit_per_hour = 5
    app = create_app(config=config, engine=make_engine(config))
    with TestClient(app) as c:
        c.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo."})
        snap = c.get("/health").json()["rate_limit"]
    assert snap["enabled"] is True
    assert snap["per_hour"] == 5
    assert snap["used_this_window"] == 1


def test_a_rejected_request_never_reaches_the_engine(config):
    # 429 is decided before admission, so a hammering caller cannot fill the
    # queue and turn everyone else's requests into 503s.
    config.rate_limit_per_hour = 1
    engine = make_engine(config)
    app = create_app(config=config, engine=engine)
    with TestClient(app) as c:
        body = {"sample": "anna_de.wav", "text": "Hallo."}
        c.post("/tts", json=body)
        before = engine._pending
        assert c.post("/tts", json=body).status_code == 429
        assert engine._pending == before


def test_untrusted_forwarded_for_cannot_dodge_the_per_ip_limit(config):
    config.rate_limit_per_ip_per_hour = 1
    app = create_app(config=config, engine=make_engine(config))
    with TestClient(app) as c:
        body = {"sample": "anna_de.wav", "text": "Hallo."}
        assert c.post("/tts", json=body).status_code == 200
        # A caller inventing a fresh address per request must not get a fresh
        # bucket while trust_forwarded_for is off.
        r = c.post("/tts", json=body, headers={"X-Forwarded-For": "9.9.9.9"})
        assert r.status_code == 429


# ---------------------------------------------------------------------------
# Generation parameter bounds
#
# Both values reach the engine unchanged and are now editable in the built-in
# web UI. A speed of 0 is undefined rather than slow, and a huge nfe_step holds
# a worker (the pool hands out exactly one per request) for minutes.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("speed", [0, -1, 3.5])
def test_tts_rejects_impossible_speed(client, speed):
    r = client.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "speed": speed})
    assert r.status_code == 422


@pytest.mark.parametrize("nfe", [0, -8, 100000])
def test_tts_rejects_impossible_nfe_step(client, nfe):
    r = client.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "nfe_step": nfe})
    assert r.status_code == 422


def test_tts_still_accepts_the_useful_range(client):
    """The guard rail must not narrow what people actually use.

    nfe 16 is the cheap-quality setting worth A/B-ing on a weak GPU: it halves
    the flow-matching passes and therefore the GPU work.
    """
    r = client.post(
        "/tts",
        json={"sample": "anna_de.wav", "text": "Hallo.", "speed": 0.5, "nfe_step": 16},
    )
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# MOSS-TTS-Nano: multilingual in one model, and it streams
# ---------------------------------------------------------------------------

def test_languages_open_for_moss(config):
    config.tts_backend = "moss"
    engine = make_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        body = c.get("/languages").json()
    assert body["locked"] is False
    assert {"en", "ja", "de", "fr"} <= set(body["options"])


def test_tts_moss_accepts_per_request_language(config):
    config.tts_backend = "moss"
    engine = make_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "language": "ja"})
    assert r.status_code == 200


def test_tts_moss_rejects_an_untrained_language(config):
    """MOSS infers the language from the text, so a bad code would not crash —
    it would return confident nonsense. Rejecting it is the useful behaviour."""
    config.tts_backend = "moss"
    engine = make_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hi.", "language": "zh-cn"})
    assert r.status_code == 400
    assert "MOSS-TTS-Nano" in r.json()["detail"]


def test_tts_answers_503_after_a_fatal_device_error(config):
    # After "device-side assert" the process is about to exit for a restart;
    # new requests get 503 ("retry shortly"), not another 500 from a dead GPU.
    calls = []
    engine = make_engine(
        config,
        fail=True,
        fail_message="CUDA error: device-side assert triggered",
        on_fatal=lambda: calls.append("exit"),
    )
    app = create_app(config=config, engine=engine)
    body = {"sample": "anna_de.wav", "text": "Hallo."}
    with TestClient(app, raise_server_exceptions=False) as c:
        c.post("/tts", json=body)  # the request that hits the fault
        r = c.post("/tts", json=body)
        health = c.get("/health").json()
    assert calls == ["exit"]
    assert r.status_code == 503
    assert "device-side assert" in r.json()["detail"]
    assert health["status"] == "failed"


def test_shutdown_reaches_the_servers_sigint_handler_and_stays_in_process():
    # Windows: os.kill(own pid, SIGINT) is TerminateProcess with exit code 2, so
    # uvicorn never shut down and the bootstrap reported exit 2 after a clean
    # "shutdown" event (E2E B10, 2026-11-26). Uvicorn's own SIGINT handler must
    # get the signal, so it stops gracefully and exits 0.
    import asyncio
    import signal

    from fastapi import FastAPI

    from src.server import _trigger_shutdown

    received = []
    previous = signal.signal(signal.SIGINT, lambda sig, _frame: received.append(sig))
    try:
        asyncio.run(_trigger_shutdown(FastAPI()))
    finally:
        signal.signal(signal.SIGINT, previous)
    assert received == [signal.SIGINT]


# ---------------------------------------------------------------------------
# OmniVoice: multilingual in one model, needs the reference transcript
# ---------------------------------------------------------------------------

def _omnivoice_engine(config):
    from conftest import FakeWorker, cpu_detection
    from src.engine import Engine
    from src.jobs import JobRegistry

    class OmniLikeWorker(FakeWorker):
        requires_ref_text = True
        max_chars_per_chunk = 1000

    built = []

    def factory(i, d):
        built.append(OmniLikeWorker())
        return built[-1]

    config.tts_backend = "omnivoice"
    engine = Engine(
        config, cpu_detection(), JobRegistry(),
        worker_factory=factory, asr=lambda a, s, l: "x", on_fatal=lambda: None,
    )
    return engine, built


@pytest.mark.parametrize("fmt", ["pcm", "wav"])
def test_omnivoice_without_a_transcript_is_a_422_and_no_rebuild(config, fmt):
    from src import i18n

    config.asr_for_missing_ref_text = False
    engine, built = _omnivoice_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "format": fmt})
        expected = str(i18n.t("omnivoice.no_ref_text"))
        health = c.get("/health").json()
    assert r.status_code == 422
    assert r.json()["detail"] == expected
    assert len(built) == 1
    assert built[0].infer_calls == 0
    assert health["queue"] == 0
    assert engine._pending == 0


def test_omnivoice_with_a_request_transcript_speaks(config):
    config.asr_for_missing_ref_text = False
    engine, built = _omnivoice_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        r = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hallo.", "ref_text": "Das ist meine Stimme."})
    assert r.status_code == 200
    assert built[0].refs[0][1] == "Das ist meine Stimme."


def test_omnivoice_rejects_a_language_outside_its_list(config):
    engine, _ = _omnivoice_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        bad = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hi.", "ref_text": "x", "language": "nl"})
        good = c.post("/tts", json={"sample": "anna_de.wav", "text": "Hi.", "ref_text": "x", "language": "ja"})
    assert bad.status_code == 400
    assert "OmniVoice" in bad.json()["detail"]
    assert good.status_code == 200


def test_languages_open_for_omnivoice(config):
    engine, _ = _omnivoice_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        body = c.get("/languages").json()
    assert body["locked"] is False
    assert body["options"] == ["de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"]


def test_health_reports_omnivoice_steps_only_for_omnivoice(config, client):
    assert "omnivoice_steps" not in client.get("/health").json()
    config.omnivoice_steps = 32
    engine, _ = _omnivoice_engine(config)
    with TestClient(create_app(config=config, engine=engine)) as c:
        assert c.get("/health").json()["omnivoice_steps"] == 32


# ------------------------------------------------- engine inventory/uninstall
LOCAL = ("127.0.0.1", 50000)
LOCAL_URL = "http://127.0.0.1:8765"
JSON = {"Content-Type": "application/json"}
XTTS_HUB = "models--tts-hub--XTTS-v2"
XTTS_LEGACY = "tts/tts_models--multilingual--multi-dataset--xtts_v2"


class _Install:
    """A fake native install: wrapper root with .state, markers and weights."""

    def __init__(self, base, config):
        self.root = base / "wrapper"
        self.state = self.root / ".state"
        self.state.mkdir(parents=True)
        self.config = config
        self.models = config.models_path

    def file(self, rel, size):
        path = self.models / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        return path

    def mark(self, *names):
        for name in names:
            (self.state / f"{name}.done").write_text("", encoding="utf-8")

    def markers(self):
        return sorted(p.stem for p in self.state.glob("*.done"))

    def client(self, client=LOCAL, base_url=LOCAL_URL, state_dir=None):
        app = create_app(config=self.config, engine=make_engine(self.config),
                         wrapper_root=self.root, state_dir=state_dir or self.state)
        return TestClient(app, client=client, base_url=base_url)

    def xtts_intact(self):
        return (self.models / XTTS_HUB / "blobs" / "b").read_bytes() == b"x" * 60


@pytest.fixture
def install(tmp_path, config):
    inst = _Install(tmp_path, config)
    inst.mark("deps-classic", "engine-f5", "engine-xtts", "model-xtts")
    inst.file(f"{XTTS_HUB}/blobs/b", 60)
    inst.file(f"{XTTS_LEGACY}/model.pth", 40)
    return inst


def _reason(r):
    return r.status_code, r.json()["detail"]["reason"]


def _post(c, engine_id="xtts", body=None, headers=JSON):
    payload = json.dumps({"confirm": engine_id} if body is None else body)
    return c.post(f"/engines/{engine_id}/uninstall", content=payload, headers=headers)


def test_health_lists_the_engines_feature(client):
    assert client.get("/health").json()["features"] == ["engines"]


def test_engines_inventory_shape(install):
    with install.client() as c:
        r = c.get("/engines")
    assert r.status_code == 200
    body = r.json()
    assert (body["managed"], body["active"], body["trash_bytes"]) == (True, "f5", 0)
    assert [row["id"] for row in body["engines"]] == list(server_module.engines.KNOWN_BACKENDS)
    xtts = {row["id"]: row for row in body["engines"]}["xtts"]
    assert xtts == {
        "id": "xtts", "name": "XTTS", "group": "classic", "installed": True, "active": False,
        "model_bytes": 100, "venv_bytes": 0, "cache_bytes": 0, "removable": True, "blocked_by": [], "problem": None,
    }


def test_uninstall_answers_the_result(install):
    with install.client() as c:
        r = _post(c)
    assert r.status_code == 200
    body = r.json()
    assert (body["engine"], body["status"], body["freed_bytes"], body["left"]) == ("xtts", "ok", 100, [])
    assert sorted((e["root"], e["path"], e["bytes"]) for e in body["removed"]) == [
        ("models", XTTS_HUB, 60), ("models", XTTS_LEGACY, 40),
    ]
    assert sorted(body["markers"]) == ["engine-xtts.done", "model-xtts.done"]
    assert body["disk"][0]["path"] == str(install.root)
    assert set(body["disk"][0]) == {"path", "free_before", "free_after"}
    assert not (install.models / XTTS_HUB).exists()
    assert install.markers() == ["deps-classic", "engine-f5"]


@pytest.mark.parametrize("path, method", [("/engines", "get"), ("/engines/xtts/uninstall", "post")])
def test_engine_endpoints_need_the_api_key(install, path, method):
    install.config.api_key = "secret"
    with install.client() as c:
        missing = getattr(c, method)(path)
        wrong = getattr(c, method)(path, headers={"Authorization": "Bearer nope"})
        ok = c.get("/engines", headers={"Authorization": "Bearer secret"})
    assert (missing.status_code, wrong.status_code, ok.status_code) == (401, 401, 200)
    assert install.xtts_intact()


@pytest.mark.parametrize("client_addr", [("192.0.2.10", 50000), ("testclient", 50000), None])
def test_non_loopback_clients_are_refused(install, client_addr):
    with install.client(client=client_addr) as c:
        assert _reason(c.get("/engines")) == (403, "not_local")
        assert _reason(_post(c)) == (403, "not_local")
    assert install.xtts_intact()
    assert install.markers() == ["deps-classic", "engine-f5", "engine-xtts", "model-xtts"]


@pytest.mark.parametrize("addr", ["::ffff:127.0.0.1", "::1", "127.0.0.2"])
def test_loopback_variants_are_accepted(install, addr):
    with install.client(client=(addr, 50000)) as c:
        assert c.get("/engines").status_code == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "null"},
    {"Origin": "http://127.0.0.1:8765"},
    {"Host": "evil.example:8765"},
    {"Host": "127.0.0.1.evil.example"},
])
def test_cross_origin_requests_are_refused(install, headers):
    with install.client() as c:
        assert _reason(c.get("/engines", headers=headers)) == (403, "cross_origin")
        assert _reason(_post(c, headers={**JSON, **headers})) == (403, "cross_origin")
    assert install.xtts_intact()


@pytest.mark.parametrize("host", ["localhost:8765", "127.0.0.1", "[::1]:8765", "LOCALHOST"])
def test_loopback_host_names_are_accepted(install, host):
    with install.client() as c:
        assert c.get("/engines", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("headers", [{}, {"Content-Type": "text/plain"}, {"Content-Type": "application/x-www-form-urlencoded"}])
def test_uninstall_needs_a_json_content_type(install, headers):
    with install.client() as c:
        assert _reason(_post(c, headers=headers)) == (415, "json_required")
    assert install.xtts_intact()


@pytest.mark.parametrize("payload", [b"", b"{}", b'{"confirm": "f5"}', b'{"confirm": "XTTS"}', b"[]", b"not json"])
def test_uninstall_needs_the_matching_confirm(install, payload):
    with install.client() as c:
        r = c.post("/engines/xtts/uninstall", content=payload,
                   headers={"Content-Type": "application/json; charset=utf-8"})
    assert _reason(r) == (403, "confirm_mismatch")
    assert install.xtts_intact()


def test_unknown_engine(install):
    with install.client() as c:
        assert _reason(_post(c, "nope")) == (404, "unknown_engine")


def test_not_managed(install):
    with install.client(state_dir=install.root / "missing-state") as c:
        assert _reason(_post(c)) == (409, "not_managed")
        assert c.get("/engines").json()["managed"] is False
    assert install.xtts_intact()


def test_unsafe_models_dir(install):
    install.config.models_dir = str(install.root)
    with install.client() as c:
        assert _reason(_post(c)) == (409, "unsafe_models_dir")
    assert install.markers() == ["deps-classic", "engine-f5", "engine-xtts", "model-xtts"]


def test_invalid_config(install):
    install.mark("engine-qwen-0.6b")
    install.config.qwen_models = {"qwen-0.6b": "x/..", "qwen-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}
    with install.client() as c:
        assert _reason(_post(c, "qwen-0.6b")) == (409, "invalid_config")
    assert (install.state / "engine-qwen-0.6b.done").exists()


def test_active_engine(install):
    with install.client() as c:
        assert _reason(_post(c, "f5")) == (409, "active_engine")
    assert (install.state / "engine-f5.done").exists()


def test_check_order_401_before_403(install):
    install.config.api_key = "secret"
    with install.client(client=("192.0.2.10", 50000)) as c:
        assert _post(c, headers={}).status_code == 401


def test_check_order_403_before_415_before_confirm(install):
    with install.client(client=("192.0.2.10", 50000)) as c:
        assert _reason(_post(c, body={"confirm": "f5"}, headers={})) == (403, "not_local")
    with install.client() as c:
        assert _reason(_post(c, body={"confirm": "f5"}, headers={})) == (415, "json_required")


def test_check_order_confirm_before_404_before_409(install):
    missing = install.root / "missing-state"
    with install.client(state_dir=missing) as c:
        assert _reason(c.post("/engines/nope/uninstall", content=b"{}", headers=JSON)) == (403, "confirm_mismatch")
        assert _reason(_post(c, "nope")) == (404, "unknown_engine")
        assert _reason(_post(c, "f5")) == (409, "not_managed")


def test_busy_while_another_uninstall_runs(install, monkeypatch):
    install.mark("engine-moss")
    entered, release = threading.Event(), threading.Event()
    real = server_module.uninstall.uninstall

    def blocking(*args, **kw):
        entered.set()
        assert release.wait(5)
        return real(*args, **kw)

    monkeypatch.setattr(server_module.uninstall, "uninstall", blocking)
    answers = {}
    with install.client() as c:
        worker = threading.Thread(target=lambda: answers.setdefault("first", _post(c)))
        worker.start()
        assert entered.wait(5)
        second = _post(c, "moss")
        active = _post(c, "f5")
        release.set()
        worker.join(5)
    assert _reason(second) == (409, "busy")
    assert _reason(active) == (409, "active_engine")
    assert answers["first"].status_code == 200
    assert (install.state / "engine-moss.done").exists()


def test_inventory_is_cached_until_an_uninstall_or_60_seconds(install, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(server_module, "_now", lambda: now[0])
    with install.client() as c:
        def xtts_bytes():
            return {row["id"]: row for row in c.get("/engines").json()["engines"]}["xtts"]["model_bytes"]

        assert xtts_bytes() == 100
        install.file(f"{XTTS_HUB}/blobs/c", 7)
        now[0] += 59
        assert xtts_bytes() == 100
        now[0] += 2
        assert xtts_bytes() == 107
        install.file(f"{XTTS_HUB}/blobs/d", 3)
        assert xtts_bytes() == 107
        assert _post(c).status_code == 200
        assert xtts_bytes() == 0


def test_inventory_started_before_an_uninstall_is_not_cached(install, monkeypatch):
    monkeypatch.setattr(server_module, "_now", lambda: 1000.0)
    entered, release = threading.Event(), threading.Event()
    real = server_module.uninstall.inventory
    calls = []

    def gated(*args, **kw):
        calls.append(1)
        value = real(*args, **kw)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return value

    monkeypatch.setattr(server_module.uninstall, "inventory", gated)

    def xtts_bytes(response):
        return {row["id"]: row for row in response.json()["engines"]}["xtts"]["model_bytes"]

    answers = {}
    with install.client() as c:
        worker = threading.Thread(target=lambda: answers.setdefault("early", c.get("/engines")))
        worker.start()
        assert entered.wait(5)
        assert _post(c).status_code == 200
        release.set()
        worker.join(5)
        fresh = c.get("/engines")
    assert xtts_bytes(answers["early"]) == 100
    assert xtts_bytes(fresh) == 0
    assert len(calls) == 2
