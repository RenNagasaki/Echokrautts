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
