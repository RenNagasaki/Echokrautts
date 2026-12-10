# HuggingFace-Cache (`src/hfcache.py`)
Aus `wrapper/src/CLAUDE.md` verschoben (2026-12-05, Budget).

- `src/hfcache.py` — **die EINE Stelle für den Umgang mit dem HuggingFace-Cache** (2026-09-10).
  Vorher entschied das jede Engine für sich, woraus zwangsläufig zwei leicht verschiedene Politiken
  werden. `use_models_dir(config)` **SETZT** `HF_HOME`/`HF_HUB_CACHE`/`HF_MODULES_CACHE` (kein
  setdefault — ein maschinenweiter Cache schickt den Worker sonst ein zweites Mal auf Download, im
  Container außerhalb des Volumes; zweimal live passiert) und muss VOR dem Import von transformers
  laufen. `silence_symlink_warning()` stellt `HF_HUB_DISABLE_SYMLINKS_WARNING` — der Hub kann auf
  einem normalen Windows-Konto keine Symlinks anlegen, erklärt das in zwei Absätzen und kopiert dann
  einfach, was funktioniert. Die Warnung ist also Rauschen vor einem Nicht-Problem, und Rauschen im
  Installationslog kostet Supportzeit (siehe die pydub/ffmpeg-Warnung, wegen der ein Nutzer schrieb).
  ⚠ **Der Fallback hat ein Race (Nutzer-Log 2026-11-01, `WinError 1314` beim XTTS-Download):**
  `are_symlinks_supported` schreibt VOR dem Test `True` in seinen Cache; `snapshot_download` (8
  Threads, so lädt Coqui XTTS) liest das in dem Fenster und ruft echtes `os.symlink`.
  `serialize_symlink_probe()` legt einen Lock um die Probe (ersetzt das Modul-Attribut in
  `huggingface_hub.file_download`) und MUSS vor jedem parallelen Hub-Download laufen — aufgerufen
  in `xtts_backend._resolve_model_dir`. F5 (`hf_hub_download`, einzeln) und MOSS (`local_dir`) sind
  nicht betroffen. Workaround für Nutzer ohne Fix: Windows-Entwicklermodus einschalten.
  **`silence_xet_warning()` (2026-09-10)** stellt `HF_HUB_DISABLE_XET` — aber **nur, wenn `hf_xet`
  wirklich fehlt**. Repos auf Xet-Speicher lassen den Hub JE DATEI warnen, dass `hf_xet` schneller
  waere; bei einem Modell mit Dutzenden Dateien ist das eine Wand aus rotem Text (vom User gemeldet:
  „die Warnungen nerven“). Ohne das Paket faellt der Download ohnehin auf normales HTTP zurueck — der
  Schalter aendert also nichts ausser der Ansage. **Die Bedingung ist tragend:** derselbe Schalter
  schaltet die Funktion AUS, unbedingt gesetzt haette er einem Nutzer, der `hf_xet` spaeter
  installiert, genau den Tempogewinn genommen, fuer den er es installiert hat.
  **Live belegt** an einem echten 44-MB-Download aus einem Xet-Repo: ohne Schalter 1 Warnung, mit
  Schalter 0, Datei kommt beide Male an.
  Benutzt von `models.py` (F5) und `moss_backend.py`.
- **XTTS ruft `use_models_dir` seit 2026-12-10** (`_resolve_model_dir` UND `XTTSWorker.__init__`, dort vor
  `import_coqui`, weil huggingface_hub den Cache-Pfad beim Import festlegt). Vorher fehlte der Aufruf:
  coqui 0.28 lädt `tts-hub/XTTS-v2` per `snapshot_download` ohne `cache_dir`, die 1,8 GB landeten im
  Home-Cache des Nutzers (Docker: `/root/.cache/huggingface`, außerhalb des Volumes, Download bei jedem
  Start) und `/engines` konnte sie nicht freigeben. Bestehende Installationen laden XTTS nach dem Update
  einmal neu nach `models/`; die alte Kopie im Home-Cache bleibt liegen (Release-Notiz).

## Wem gehört was unter `models/` (2026-12-07, Engine-Deinstallation)
- `model_paths(config, engine_id)` in jedem Modell-Modul nennt die Pfade einer Engine, ob sie
  existieren oder nicht; **eine neue Engine muss es liefern**, sonst gibt `/engines` ihren Platz nie frei.
  `hfcache.repo_cache_paths(models, repo)` = `models--org--name` + `.locks/models--org--name`;
  `hfcache.safe_relative` lehnt Repo-ids/Revisionen mit leerem, `.`- oder `..`-Segment, `\` oder `:` ab
  (sonst führte z. B. `x/..` aus dem Ordner heraus) → 409 `invalid_config`.
- Zuordnung (aus dem Quellcode von f5-tts 1.2.0, coqui-tts 0.28.0, pocket-tts 4.0.1, omnivoice 0.2.1,
  faster-qwen3-tts 0.5.4 gelesen; f5-tts/coqui-tts sind nicht gepinnt):
  - f5: Hub-Cache jeder `languages[*].hf_repo`, `SWivid/F5-TTS` (en-Basis, `cached_path`), `charactr/vocos-mel-24khz` (Vocoder).
  - xtts: `tts/tts_models--multilingual--multi-dataset--xtts_v2` (alte Ablage, coqui legt sie noch leer an) + Hub `tts-hub/XTTS-v2`.
  - moss: `moss_tts_nano`, `moss_audio_tokenizer_nano`, `moss-scratch`, deren `modules/transformers_modules/<ordner>`; `moss_onnx` (ONNX-Modul).
  - pocket: ganzer Ordner `pocket` (alle Revisionen) + Hub `kyutai/pocket-tts-without-voice-cloning` (Rückfall).
  - qwen-*: `qwen/<repo>` der Größe + Hub des Repos; ist keine andere Größe installiert, ganz `qwen/`.
  - omnivoice: ganzer Ordner `omnivoice` + Hub des Repos + `eustlb/higgs-audio-v2-tokenizer` (Rückfall).
  - Gemeinsam, nie gelöscht: Whisper (`openai/whisper-large-v3-turbo`), `xet`, Token-Dateien, die Wurzeln
    `.locks`, `modules`, `modules/transformers_modules`, `tts`, `echokraut_custom`.
- **Live abgeglichen 2026-12-07** (Windows, NVIDIA, f5 + xtts + qwen-0.6b + pocket installiert): jeder
  Eintrag unter `models/` war einer Engine zugeordnet, die Summen von `/engines` stimmten byte-genau mit
  `dir`. Qwen legt keine Hub-Kernels ab (kein `modules/transformers_modules`), aber einen leeren
  Hub-Rest `models--Qwen--…` (40 B, gehört zur Größe). Nicht zugeordnet und deshalb geteilt:
  `xet` und `.agent_harnesses.json` (huggingface_hub, ~9 KB). Die Deinstallation von qwen-0.6b meldete
  9,159 GB frei, die gemessene Änderung war 9,236 GB (0,8 % Abweichung, uv-Hardlinks zählen nicht mit).
