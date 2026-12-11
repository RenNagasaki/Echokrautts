# HTTP-Schicht (`wrapper/src/server.py` und Umfeld)
Aus der Root-`CLAUDE.md` verschoben (2026-11-13).

## Module
- `src/inline_ref.py` — **Inline-Referenz (2026-11-08, Plan `echokraut/docs/plans/game-voice-reference.md`
  §2.4, Phase 3).** `/tts` nimmt statt `sample` auch `ref_audio` (base64 PCM s16le 24 kHz mono) +
  `ref_text` (Pflicht, Spieltext) + optional `ref_ids`. `build_reference` → `InlineReference`
  (`voice_id` = sha256 der Clip-IDs, ohne IDs von Audio+Text; Text und Audio NICHT im repr). **Nur RAM:**
  kein `samples/`, kein Temp-File, die `SampleService` (Sidecar, ASR-Fallback, Transkript-Cache) wird
  für Inline nie gefragt. Der Worker bekommt das OBJEKT statt `str(path)` (`engine._worker_ref`) und
  meldet `supports_inline_reference`; `Engine.supports_inline_reference` ist alles-oder-nichts über den
  Pool → `/health inline_reference`, sonst `/tts` 501. `ConditioningCache` = LRU je Worker
  (`inline_ref_cache_size`). Grenzen `inline_ref_max_seconds` (15 s; F5s Budget `22 - ref_s` würde bei
  langer Referenz negativ).
  **Je Engine geprüft (Quellen gelesen, nicht live):** ⚠ **F5 `F5TTS.infer` schreibt bei JEDER neuen
  Referenz eine Temp-WAV** (`preprocess_ref_audio_text`, f5-tts 1.1.22) → `F5TTSWorker._infer_inline`
  ruft `infer_batch_process((tensor, sr), …)` direkt und wiederholt nur Satzende + `max_chars`-Formel
  von `infer_process` (kein Stille-Trimmen: würde Audio und Text entkoppeln). **XTTS**
  `_inline_latents` baut `get_conditioning_latents` aus `get_speaker_embedding` +
  `get_gpt_cond_latents` (Tensoren, 22050 Hz, Längen 6/6 = coqui-Defaults). **MOSS ONNX**
  `_encode_inline` = Vendor-`encode_reference_audio` ohne `torchaudio.load` (eine `codec_encode`-Session).
  **MOSS PyTorch: NICHT unterstützt** — `NanoTTSService.synthesize_stream` verlangt einen existierenden
  Pfad. **Live (GPU) noch ungetestet.**
- `src/asr.py` — `whisper_transcribe(audio, sr, lang)` für **`POST /asr-check`** (Audio rein, `{text,
  seconds}` raus, nichts gespeichert, ≤ 30 s). Nutzt F5s Whisper-Pipeline mit `{"raw", "sampling_rate"}`,
  **wenn f5-tts installiert ist** (eine Whisper im VRAM), sonst eine eigene `transformers`-Pipeline mit
  gleichem Modell/Argumenten (Lazy-Install: unter XTTS/MOSS/Qwen fehlt f5-tts, 2026-11-12)
  — NIE `F5TTSWorker.transcribe` (geht über die Temp-WAV). In der Engine injizierbar (`asr=`), im
  Server per `asyncio.Lock` serialisiert (Pipeline ist global, nicht threadsicher; asyncio statt
  Thread-Lock, damit Wartende keine Executor-Threads der TTS-Worker blockieren), 503 ab `max_queue`.
  **`_quiet_libraries()`** (2026-11-14): transformers + huggingface_hub nur während des Whisper-Laufs auf
  „nur Fehler“ (`chunk_length_s is very experimental`, Logits-Processor, `clean_up_tokenization_spaces`,
  `torch_dtype`, HF_TOKEN-Hinweis), danach altes Level zurück. Qwen ruft Whisper je Stimme OHNE `.txt`
  EINMAL (Sidecar wird geschrieben); die erste solche Zeile zahlt das Laden von Whisper (live ~10 s).
  **Leerlauf-Freigabe (2026-12-05):** die EIGENE Pipeline wird nach `IDLE_RELEASE_SECONDS` (60 s)
  ohne Aufruf verworfen + `torch.cuda.empty_cache()` (Timer-Thread, Generationszähler: ein Timer, der
  während eines späteren Aufrufs feuert, ist veraltet und gibt nichts frei; Modul-Lock, weil auch der
  Sidecar-Rückfall aus einem Worker-Thread kommt). Grund: ~1,5 GB VRAM, nur stoßweise gebraucht
  (Spielstimmen-Ranking, neue Stimme ohne `.txt`). Live unter OmniVoice: Prozess 4,34 → 2,49 GB,
  Neuladen 1,7 s statt 0,37 s warm. F5s Pipeline bleibt (gehört F5, braucht sie selbst).
- **`POST /speaker-embedding`** (2026-11-15, Plan `echokraut/docs/plans/game-voice-reference.md` §11.3):
  Audio rein (wie `/asr-check`), L2-normierter Sprechervektor raus, nichts gespeichert. Worker-Protokoll
  optional: `speaker_encoder` (Name des Vektorraums) + `speaker_embedding(audio, sr)`. **Qwen**:
  `model.model.model.extract_speaker_embedding` (24 kHz, Name `<backend>-xvector`, 0.6B und 1.7B sind
  verschiedene Räume), **XTTS**: `get_speaker_embedding` (22,05 kHz, 512 Werte, `xtts-v2-speaker`).
  `Engine.speaker_encoder` ist alles-oder-nichts über den Pool UND verlangt denselben Namen je Worker;
  sonst 501. `Engine.speaker_embedding` **leiht sich einen freien Worker** (`_free.get()`) wie ein
  `/tts` — das Modell darf nicht zwei Dinge gleichzeitig tun —, wartet also hinter Generierungen.
  Server: eigener `asyncio.Lock` (nicht der Whisper-Lock), 503 ab `max_queue`, 1–30 s, Nullvektor → 500.
  `/health`: `speaker_embedding` (bool) + `speaker_encoder`. **Messung (deutsche FFXIV-Clips):** rohe
  Vektoren liegen alle bei ~0,98 Kosinus — erst Zentrieren auf den Mittelwert vieler Clips macht sie
  brauchbar; XTTS trennt Sprecherwechsel deutlich besser als Qwen (Details im Plugin-Plan §11.8).
  Tests: `tests/test_speaker_embedding.py` (Fake-Encoder über `make_engine(speaker=…)`).
- `src/server.py` — `create_app(config, engine=None)`: lifespan builds+starts engine, emits `ready`,
  parent-PID watchdog. Endpoints: `/tts` (StreamingResponse), `/samples`, `/languages`, `/cancel/{id}`,
  `/jobs/{id}`, `/health`, `/asr-check`, `/shutdown`, `/` (web UI). Optional Bearer `api_key`.
  - **`TtsRequest.format`** (`"pcm"` default · `"wav"`): wav **buffers the whole clip** and prepends
    a RIFF header (`src/wav.py`), because a browser cannot play headerless PCM. Streaming is given
    up knowingly in that mode — a correct header needs the total length, and the alternative (a
    header claiming an unknown size) is honoured inconsistently across browsers. Validation,
    admission, job and cancel are identical on both paths; an unknown format is a 400.
  - **`/languages`** answers `{active, options, locked, reason}`. It exists so the UI does not have
    to re-implement the backend rule: F5 loads one finetune per process (→ `locked: true`, options =
    just the active language), XTTS is multilingual in one model (→ all `XTTS_LANGUAGES`).
  - **`/` serves `src/static/index.html` and is the ONE endpoint not behind the API key** — you have
    to be able to load the page in order to type the key into it; everything the page then calls is
    protected as usual. Missing file → 404 JSON, never a crash.
- `src/static/index.html` — the built-in test page: one self-contained file, no build step, no CDN
  (must work offline and in the container). Requests `format:"wav"` and plays the blob in an
  `<audio>` element; revokes the previous blob URL on each run or every generation leaks one. Key is
  kept in `localStorage`. Ships in the image via `COPY wrapper/src ./src`.
  - **Schickt `speed` UND `nfe_step`** (seit 2026-09-07). Das Feld war im `/tts`-Body längst da, aber
    nur über die HTTP-API erreichbar — weshalb der Hörvergleich 32 gegen 16 nie gemacht wurde.
    `nfe_step` ist der billigste Tempo-Hebel: halbe Schrittzahl ≈ halbe GPU-Arbeit (5090, gleicher
    Satz: rtf 0,32 bei 32 gegen 0,17 bei 16). Es ist **F5-only** — XTTS klont aus dem Audio und
    ignoriert den Wert, das Feld wird dort also deaktiviert statt still wirkungslos zu sein. Die
    Statuszeile nennt den benutzten Wert neben dem rtf, damit ein A/B-Lauf sich selbst dokumentiert.
  - **`server.TtsRequest` begrenzt seither `speed` (0 < s ≤ 3) und `nfe_step` (4…128).** Beide gehen
    unverändert in die Engine, und beide sind jetzt Formularfelder: `speed = 0` ist nicht langsam
    sondern undefiniert, und ein riesiger `nfe_step` belegt einen Worker minutenlang (der Pool gibt
    genau einen je Anfrage aus) — auf einer geteilten Instanz ein billiger Stillstand.
- `src/ratelimit.py` — `RateLimiter` (sliding one-hour window; `rate_limit_per_hour` global +
  `rate_limit_per_ip_per_hour`, both 0 = off) + `client_address()`. **Not back-pressure:**
  `engine.admit()` answers 503 "busy now", this answers **429** "your share for this hour" — and it
  is checked BEFORE `admit()` so a rejected caller never occupies queue space (test asserts
  `_pending` is unchanged). Only `/tts` is limited; `/samples`, `/languages`, `/health` and the UI
  stay open or the page locks itself out. Four decisions that are easy to get wrong: **sliding**
  window (fixed buckets let a caller spend two quotas across the boundary); **only accepted requests
  are counted** (counting rejections lets a hammering client extend its own lockout forever); both
  counters are charged **together or not at all** (else the per-IP window drains while the global
  limit does the rejecting); `X-Forwarded-For` only with `trust_forwarded_for` (otherwise any caller
  invents an address per request and the per-IP limit is worthless). Memory: entries are pruned on
  their own check, plus a **periodic sweep** (`SWEEP_EVERY`, injectable) for clients that go quiet —
  they are never checked again, so without it the table aged only by hitting `MAX_TRACKED_CLIENTS`.
  The clock is `time.monotonic` (an NTP/DST jump must not hand out free quota) and injectable, so a
  one-hour window is tested in microseconds.
- `src/wav.py` — `wav_header()` / `wrap_pcm()`: the 44-byte canonical RIFF header, hand-written and
  unit-tested against stdlib `wave` (a parser accepting it is the actual contract).
- `src/response_cache.py` — **Antwort-Cache + geteilte Generierung (2026-11-13, auf der Platte seit
  2026-12-11, Plan `2026-12-10-response-cache-disk`).** `response_cache_minutes` Default 5, `0` = aus
  (kein Speichern, kein Teilen, Ordner bleibt unberührt — das Plugin schickt 0 für seine abgehakte
  Checkbox, deshalb heißt dauerhaft `-1`), `-1` = für immer. Andere Werte, `nan`,
  `response_cache_sweep_minutes <= 0` → `response_cache_reason` (i18n) als fatales NDJSON-Error im
  `lifespan` VOR dem `if eng is None`-Zweig. Kein Größenlimit, auch kein MB-Deckel mehr.
  **Laufende** Generierungen wie bisher nur im RAM (`SharedGeneration`, asyncio-Task über
  `eng.stream(producer_job, …)`, Clients per `subscribe()` erst Puffer, dann live, Warten in
  50-ms-Scheiben). **Jeder Client hat einen EIGENEN Job** (`X-Job-Id`); der Producer-Job wird nie
  herausgegeben, `detach()` zählt herunter, erst bei 0 wird er gecancelt; nur `complete` wird
  gespeichert; ein laufender Eintrag mit schon gecanceltem Producer wird nicht mehr geteilt.
  **Fertige** Einträge: rohe s16-PCM-Datei `<cache root>/<engine>/<CACHE_FORMAT>-<fp[:16]>/<h[:2]>/<h>.pcm`
  (`.part` per `mkstemp` + `os.replace`, mtime = Erzeugung mit injizierbarer Wanduhr). Bis die Datei
  liegt, steht die Generierung in `_pending` und gilt als HIT (sonst würde das „hit direkt nach
  bypass“ des Plugin-Selbsttests zum miss). **Alle Cache-Datei-I/O auf EINEM Thread** (FIFO): Lesen,
  Ersetzen, Löschen derselben Datei überlappen nie (auch Windows-Sperren). Sequenznummer je
  Eintrags-Hash, ein veralteter Schreibauftrag wird übersprungen; `_pending` wird nur entfernt, wenn
  es noch dieselbe Generierung ist. Lookup-Reihenfolge laufend → pending → Platte, nach dem Warten
  auf die Platte erneut `join_existing`; `server.tts` prüft vor `admit()` noch einmal (nicht bei
  `no_cache`). Ein Platten-Treffer ist eine fertige Generierung mit nicht registriertem DONE-Job.
  **Fingerprint-Ordner** (einmal in `create_app`): sha256 aller Config-Felder außer
  `OPERATIONAL_FIELDS` (feste Liste; ein neues Feld macht den Cache im Zweifel ungültig, ein Test
  zwingt zur Einordnung jedes neuen Felds) plus Stempel des Custom-Modell-Ordners. **Eintrags-Hash**:
  Backend, aufgelöste Sprache, Text, Stimme (`SampleService.voice_stamp`: Name/Größe/mtime_ns aller
  AUDIO-Clips der Stimme, Sidecar-`.txt` bewusst NICHT, weil ASR sie bei der ersten Generierung
  schreibt; Inline: `voice_id`, sha256 von `ref_text` und von `ref_audio`), Request-`ref_text`,
  `speed`, `nfe_step`. Antworten aus Inline-Referenzen werden gespeichert (User 2026-12-10), die
  Referenz selbst nie. **Sweep** im Hintergrund beim Start und alle `response_cache_sweep_minutes`,
  ein Auftrag je Shard/Fremdordner (Lookups kommen dazwischen): abgelaufene `.pcm`, `.part` > 1 h,
  Fremd-Fingerprint-Ordner — bei Fenster > 0 nach Alter der Dateien, bei `-1` ganz, wenn ihr
  `.last-used` älter als `response_cache_stale_days` ist (None = auto: 30, wenn vom lokalen Plugin
  gestartet, sonst 0 = nie; User 2026-12-11). Weil der Bootstrap dem Server IMMER eine `parent_pid` gibt
  (notfalls seine eigene), entscheidet `bootstrap._server_env` anhand eines expliziten `--parent-pid`
  und reicht den Wert als `F5W_RESPONSE_CACHE_STALE_DAYS` durch; `"auto"` in config.json = None. Nicht passende Dateien bleiben.
  Zähler inkrementell, `/health` scannt nie. Beim Beenden: Sweep abbrechen, Executor bis 5 s leeren.
  Plattenfehler → `ndjson.log_once`-Warnung je Art, Antwort normal, nichts gespeichert. Nur eine NEUE
  Generierung ruft `eng.admit()`; Treffer/Teilen kosten keinen Worker, der Rate-Limiter zählt jede
  Anfrage. Header `X-Cache` (miss/shared/hit/bypass/off), `/health response_cache`: `enabled,
  forever, minutes, stale_days, dir` (Config-String, nie der absolute Pfad), `entries, mb, running,
  hits, shared, misses, bypassed`. Die Web-UI schickt immer `no_cache: true`. Tests:
  `tests/test_response_cache.py`; `conftest.py` biegt `Config.response_cache_path` für alle Tests nach
  `tmp_path` um.
- **OmniVoice (2026-12-03):** `/health` trägt `omnivoice_steps` (int) nur bei Engine `omnivoice`, bei allen
  anderen fehlt das Feld. `/tts` ohne Transkript für die Referenz → **422** mit `omnivoice.no_ref_text`
  (Vorprüfung in `server.py` vor `admit()` über `Engine.resolve_ref_text`, `MissingRefText`;
  `Engine.stream` prüft noch einmal vor der Worker-Vergabe), nie 500 + Worker-Neubau.
- **Engine-Deinstallation (2026-12-07, Plan `2026-12-07-engine-uninstall`):** `GET /engines` und
  `POST /engines/{id}/uninstall` (Logik `src/uninstall.py`, Installationsstand `src/install_state.py`).
  Zweck: eine NICHT aktive Engine ohne Neustart entfernen, um Platz freizugeben (das Plugin zeigt es im
  Backend-Tab). `/health.features` enthält `"engines"`; ein 404 OHNE `detail.reason` heißt also
  "Wrapper zu alt", ein 404 mit `reason: unknown_engine` eine unbekannte id.
  - `GET /engines` -> `{managed, active, trash_bytes, engines: [{id, name, group, installed, active,
    model_bytes, venv_bytes, cache_bytes, removable, blocked_by, problem}]}` in `KNOWN_BACKENDS`-Reihenfolge.
    `cache_bytes` (seit 2026-12-11) = Antwort-Cache-Ordner der Engine; zählt nicht in `removable`.
    `venv_bytes` = was das venv freigäbe (0, wenn eine andere installierte Engine der Gruppe es
    behält). Gezählt wird nur, was Löschen wirklich frei macht: Dateien mit `os.lstat().st_nlink == 1`
    (uv verlinkt venv-Dateien per Hardlink aus seinem Cache), Links nie verfolgt. Berechnet im Executor,
    60 s bzw. bis zur nächsten Deinstallation gecacht; ein `GET`, das vor dem Ende einer Deinstallation
    begann, liefert sein Ergebnis aus, legt es aber nicht in den Cache (Generationszähler).
    `problem`: `null`, `unsafe_cache_dir` (Cache-Wurzel unsicher, siehe engine-uninstall.md), `unsafe_models_dir` (Modellordner = Laufwerkswurzel/Home/Wrapper-Ordner/dessen
    Vorfahr; dann wird nichts gezählt) oder `invalid_config` (ein Config-Eintrag der Engine ist
    ungültig, z. B. eine kaputte Qwen-Repo-id). `removable` = `managed` UND nicht aktiv UND
    `problem == null` UND `blocked_by` leer UND (installiert ODER `model_bytes + venv_bytes > 0`).
    **`model_bytes` NICHT über Zeilen summieren:** ist keine Qwen-Größe installiert, melden beide
    Qwen-Zeilen denselben Ordner `models/qwen`, und ein verwaistes Gruppen-venv (kein Engine-Marker
    der Gruppe) steht in jeder Engine-Zeile dieser Gruppe.
  - `POST /engines/{id}/uninstall` mit `Content-Type: application/json` und `{"confirm": "<id>"}`.
    Prüfreihenfolge: 401 (API-Key) -> 403 `not_local` (nur Loopback, auch `::ffff:127.0.0.1`) -> 403
    `cross_origin` (JEDER `Origin`-Header, auch `null`; `Host` nicht localhost/127.0.0.1/[::1]) -> 415
    `json_required` -> 403 `confirm_mismatch` -> 404 `unknown_engine` -> 409 `not_managed` (kein
    `.state`, z. B. Docker) / `unsafe_models_dir` / `unsafe_cache_dir` / `invalid_config` -> 409 `active_engine` (auch jedes
    Ziel, das `sys.prefix` enthält) -> 409 `busy`. Fehlerform `{"detail": {"reason", "message"}}`.
    **Warum so streng:** `api_key` ist per Default leer; ohne Origin-/Content-Type-Prüfung könnte jede
    Webseite im Browser des Nutzers per `fetch` ohne Preflight eine Engine löschen. Hinter einem
    lokalen Reverse-Proxy ist die Loopback-Prüfung wertlos (jeder Aufrufer sieht lokal aus).
  - Antwort `{engine, status: ok|partial, freed_bytes, disk: [{path, free_before, free_after}] je
    Laufwerk, removed, left: [{path, root, reason, bytes}], markers}`. `left`-Gründe: `rename_failed`,
    `trash_failed`, `trash_pending`, `foreign_trash`, `marker_failed`, `outside_models_dir`,
    `shared_root`, `contains_shared`. `rename_failed` und `trash_failed` (Papierkorb ließ sich nicht
    anlegen, z. B. schreibgeschützter Ordner; das Ziel bleibt intakt) tragen zusätzlich `error` (Text
    der OS-Meldung). `marker_failed`: ein Marker ließ sich nicht löschen → KEIN Ziel wird angefasst,
    jedes steht mit diesem Grund in `left` (bereits gelöschte Marker bleiben weg).
    **`freed_bytes` enthält auch Bytes, die noch im Papierkorb liegen** (`trash_pending`, z. B.
    gesperrte Datei unter Windows): sie sind erst nach dem nächsten Leeren wirklich frei. Wer
    `freed_bytes` mit `free_after - free_before` vergleicht, zieht die `trash_pending`-Bytes vorher
    ab. `free_before`/`free_after` sind `null`, wenn das OS den freien Platz nicht liefern kann; das
    Ergebnis kommt trotzdem.
  - Ablauf und Regeln (was wem gehört, Marker zuerst, Papierkorb): `docs/claude/engine-uninstall.md`.
