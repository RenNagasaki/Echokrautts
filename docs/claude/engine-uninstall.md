# Engine-Deinstallation (`src/install_state.py`, `src/uninstall.py`)
2026-12-07, Plan `2026-12-07-engine-uninstall`. HTTP-Vertrag: `docs/claude/http-api.md`.

- **`src/install_state.py`** ist die EINE Stelle für Marker-Namen, venv-Ordner je Gruppe, das
  Erkennungs-Backend aus `detection.json`, `models_dir_problem` und den Papierkorb. Der Bootstrap ruft
  es über dünne Wrapper (`_marker`, `_env_dir` …), die `STATE_DIR`/`WRAPPER_ROOT` zur Laufzeit lesen,
  damit das Monkeypatching der Tests weiter greift. `model_markers` nimmt nur Marker GENAU dieser id
  (nie die einer längeren id mit gleichem Präfix).
- **`src/uninstall.py`** (HTTP-Vertrag: `docs/claude/http-api.md`). Ablauf: alle Ziele berechnen und
  prüfen → Marker löschen (Modell, `engine-<id>`, `deps-<gruppe>` wenn das venv geht) → jedes Ziel mit
  EINEM Rename in `.echokrautts-trash` auf demselben Laufwerk verschieben (`<wrapper>` für venvs,
  `<models>` für Gewichte, `<cache root>` für den Antwort-Cache) → Papierkorb löschen. **Warum Rename statt `rmtree`:** ein abgebrochenes
  `rmtree` (Host-Neustart, `take_over`, Windows-Sperre) kann torch/transformers stehen lassen und das
  Engine-Paket löschen; `step_deps` sieht dann ein gesundes Fundament, „repariert“ per `uv pip install`
  ohne `--reinstall` mit einem No-op, und die Engine lädt nie wieder. Ein Rename passiert ganz oder gar
  nicht; ein gescheitertes Ziel bleibt intakt und steht in `left`.
- venv: nur wenn keine andere installierte Engine in derselben Gruppe liegt (`group_for` mit dem
  Erkennungs-Backend: Pocket auf `rocm_win` → `.venv-cpu`). Die aktive Engine zählt immer als
  installiert; ein Ziel, das `sys.prefix` enthält, wird abgelehnt. Paket-Deinstallation per
  `uv pip uninstall` in einer geteilten Gruppe gibt es bewusst NICHT (geteilte Abhängigkeiten).
- Gewichte: Vereinigung der `model_paths(config, id)` aus `model_module` + `optional_model_modules`
  (Zuordnung: `docs/claude/hfcache.md` › Wem gehört was). Nie gelöscht: Whisper, `xet`, Token-Dateien,
  `echokraut_custom`, `samples`, die Wurzeln `.locks`/`modules`/`transformers_modules`/`tts`, und alles,
  was eine andere installierte Engine nennt. Pfadschutz: Ziel strikt unter `models_path` (oder ein
  eigener venv-Ordner), nach `realpath` des Elternordners und `normcase`; ein Link wird als Link
  entfernt; `models_path` = Laufwerkswurzel/Home/Wrapper-Ordner/dessen Vorfahr → 409
  `unsafe_models_dir`. Gelöscht wird nur über `install_state.remove_path`.
- **Antwort-Cache (2026-12-11, Plan `2026-12-10-response-cache-disk`):** Ziel ist der ganze Ordner
  `<response_cache_path>/<id>` (alle Fingerprint-Ordner), wenn er existiert; `root`-Label `cache`,
  Pfad relativ zur Cache-Wurzel. Eigener Papierkorb `<cache root>/.echokrautts-trash`, weil die
  Cache-Wurzel per Einstellung auf einem anderen Laufwerk liegen kann (Docker lehnt Deinstallation
  ohnehin als `not_managed` ab). `install_state.cache_dir_problem` → 409 `unsafe_cache_dir`, wenn die
  Cache-Wurzel Laufwerkswurzel/Home/Wrapper-Ordner/dessen Vorfahr ist oder gleich dem Modell- oder
  Samples-Ordner ist bzw. ihn enthält. Die `<cache root>/<id>` aller anderen Engines sind geteilte
  Wurzeln, also nie Ziel. `trash_roots(config, wrapper_root)` liefert Wrapper, Modelle und
  Cache-Wurzel (die beiden letzten nur, wenn sicher); Aufrufer: Deinstallation, `trash_bytes` im
  Inventar, `bootstrap._purge_trash`. `/engines`-Zeilen tragen `cache_bytes`, `removable` bleibt bei
  Modell- und venv-Bytes.
- **Papierkorb:** `.echokrautts-trash` mit Marker-Datei; geleert nur mit Marker und nur nach
  `models_dir_problem`-Prüfung (`install_state.trash_roots`), am Anfang jeder Deinstallation und im
  Bootstrap direkt nach `_claim_install_folder()`. Ein fremder `.echokrautts-trash` ohne Marker wird
  nie übernommen (`left`: `foreign_trash`); lässt sich der Papierkorb nicht anlegen, bleibt das Ziel
  intakt (`left`: `trash_failed`). In `.gitignore` und `.dockerignore`.
