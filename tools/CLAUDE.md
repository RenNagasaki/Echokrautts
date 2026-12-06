# Werkzeuge (`tools/`)
Aus der Root-`CLAUDE.md` verschoben (2026-11-13). `tools/pocket-mirror.py`: siehe `docs/claude/engines.md` (Pocket).

## Windows-Test vom Mac (`tools/windows-test.sh` + `tools/windows-test.ps1`, 2026-11-08)
- Testet den **echten Windows-Installationsweg** (das kann die Linux-CI nicht): Arbeitskopie per
  `git ls-files -co | tar | ssh` auf den Gaming-PC (`E:/EchokrauttsTest`, C: hat zu wenig Platz) →
  je Engine `install_win.ps1 --start` → `/health` (CUDA-Erkennung, bei moss CPU) → `/samples` →
  `POST /tts` (WAV ≥ 0,5 s) → `/shutdown`. Ergebnisse (NDJSON-Log, `detection.json`, `/health`, WAV)
  per scp nach `windows-test-out/` (gitignored). Startbar vom User oder von Claude:
  `tools/windows-test.sh [xtts|f5|moss … | all] [--amd] [--keep] [--cold] [--no-wake]`.
- **Drei Skripte:** `windows-test.ps1` testet EINE Engine; `windows-test-all.ps1` (läuft auf Windows)
  macht die Schleife über alle Engines (Varianten `pocket-6`, `omnivoice-8/-32`, Erwartung an Gerät
  und Erkennung, Platzwarnung unter 60 GB) und druckt die Übersicht; `windows-test.sh` (Mac) weckt,
  kopiert, ruft `windows-test-all.ps1` einmal per ssh auf und holt `windows-test-out/` per scp.
  Jede Engine läuft als eigener `powershell.exe`-Prozess, weil `windows-test.ps1` mit `exit` endet.
- **Ergebnis je Engine:** `windows-test.ps1` schreibt `result-<tag>.json` (Status, Fehlertext, erkanntes
  Backend, Gerät laut `/health`, Audiodauer, Zeit kalt/warm, GPU-Namen aus `Win32_VideoController`);
  `windows-test-all.ps1` druckt daraus am Ende eine Tabelle. Eine fehlschlagende Engine stoppt die übrigen nicht.
  Auch ein Wurf mitten im Test (z. B. HTTP 500 von `/tts`) landet über `catch` als FAIL in der Datei.
- **Bewusst nicht in GitLab** (User-Entscheidung 2026-11-08: kein Runner, kein Extra-Konto auf dem PC).
  Läuft per ssh unter dem normalen PC-Konto; ssh-Alias `gaming-pc` und Schlüssel kommen aus dem
  Repo `private/streaming-pc` (`mac/install-mac.sh`, `steps/20-openssh.ps1`, Standard-Shell PowerShell).
- **Voice-Pack:** die native Installation bringt absichtlich keine Stimmen (das Plugin liefert sie) — ist
  `samples/` leer, ruft der Test `python -m src.voicepack` auf, wie es sonst das Plugin täte, bis zu
  dreimal mit 30 s Pause (am 2026-12-05 kostete ein einzelnes `getaddrinfo failed` sonst F5 den Lauf).
- **Erster grüner Lauf 2026-11-08** (RTX 5090, CUDA cu128 erkannt): xtts 4,1 s Audio in 18 s (inkl.
  Aufwärmen), f5 2,4 s in 17 s, moss (CPU/ONNX) 2,9 s in 2,1 s; frische Installation bis `/health`
  ~10 min, belegt ~18 GB auf E:.
- Ohne `--keep` jedes Mal eine frische Installation (Ordner wird gelöscht, alte Server-Prozesse aus dem
  Ordner beendet); die erste Engine installiert, die weiteren nutzen dieselbe Installation. Schläft der
  PC, weckt das Skript ihn per WoL (Broadcast aus dem Heimnetz).
- ⚠ **Port 8765 ist der Port des echten Plugin-Wrappers.** Früher testete der Test genau dort: er las
  dann dessen `/health` (falsche Engine → FAIL), und `Stop-Server` schickte ihm `/shutdown` — beendete
  also die laufende Plugin-Instanz (passiert zweimal am 2026-12-05). Seitdem nutzt der Test Port
  **18765**, bricht ab, wenn dort schon ein Server antwortet, und schickt `/shutdown` nur an einen
  Server, den er selbst gestartet hat.

- ⚠ Remote-Befehle laufen in `powershell -c`: ohne `exit 0` am Ende meldet ssh den Status des letzten
  Befehls — ein `Remove-Item -ErrorAction SilentlyContinue` ins Leere ergibt Exit 1. Binärdaten nie per
  `tar -cf -` über PowerShells stdout zurückholen (PS 5.1 kann umkodieren), deshalb scp.
- ⚠ **ssh-Sitzungen auf dem PC laufen erhöht (Admin)** → uvs Python unter `%APPDATA%\uv\python`
  (Junction `cpython-3.11-…`, vom normalen Konto angelegt) scheitert mit `os error 448` „nicht
  vertrauenswürdiger Bereitstellungspunkt“ (Windows lässt erhöhte Prozesse keiner Junction eines
  nicht erhöhten folgen). Dasselbe gilt für die Verknüpfung `%USERPROFILE%\.local\bin\python3.11.exe` im PATH. Der Test setzt deshalb `UV_PYTHON_INSTALL_DIR`/`UV_PYTHON_BIN_DIR` in den Testordner und `UV_PYTHON_PREFERENCE=only-managed`. Für echte
  Nutzer wohl irrelevant (Starter und Plugin laufen nicht erhöht) — **außer** jemand startet den
  Installer einmal normal und einmal „als Administrator“.

## AMD-Test (2026-12-05)
- **Tester-Kit (der Normalfall):** `python build-release-zip.py --amd-test-kit` schreibt
  `wrapper/EchokrauTTS-AMD-Test.zip` (gitignored): `AMD-Test.bat` im Wurzelordner, daneben `wrapper/`
  (dieselbe Dateiliste wie das Release) und `tools/windows-test*.ps1`. Der Tester entpackt es auf ein
  Laufwerk mit ~60 GB frei, schließt das Spiel, doppelklickt `AMD-Test.bat` (SmartScreen: „Weitere
  Informationen → Trotzdem ausführen“) und schickt die `test-result.zip` zurück, die danach neben der
  Bat liegt (Logs, `detection.json`, `/health`, WAVs, `result-*.json`; der Explorer öffnet sich dort).
  Die Bat ruft `windows-test-all.ps1 -ExpectBackend rocm_win -Pack`. Kein ssh, kein Python vorausgesetzt.
- **Inhalt von `test-result.zip` (für die Auswertung reicht diese eine Datei):** je Engine die Dateien oben,
  dazu `console.log` (alles aus dem Fenster, per `Start-Transcript`; die Engine-Prozesse laufen durch
  `| Out-Host`, sonst fehlte ihre Ausgabe), `system.txt` (OS, CPU, RAM, je GPU VRAM/Treiber/Adrenalin
  aus dem Registry-Zweig der Anzeigeklasse, weil `Win32_VideoController.AdapterRAM` bei 4 GB kappt) und
  `packages-<venv>.txt` (`tools/windows-test-env.py` mit dem Python jeder venv: torch-Version, HIP/CUDA,
  `torch.distributed`, sichtbare GPUs, alle Pakete; ein Datei-Skript statt `python -c`, weil PS 5.1
  doppelte Anführungszeichen an native Programme verstümmelt). Das Zip wird **nach jeder Engine neu
  geschrieben**, also bleibt bei einem Abbruch der Stand bis dahin; die Bat sagt das dem Tester und auch,
  dass Pfade in den Logs seinen Windows-Benutzernamen enthalten können.
  Am 2026-12-05 auf dem NVIDIA-PC frisch entpackt mit `-ExpectBackend cuda -Engines f5,moss -Pack`
  geprüft: beide OK, `test-result.zip` 210 KB.
- **Einstellungsvarianten (2026-12-06):** ein Engine-Eintrag darf `+variante` tragen (`xtts+native`,
  `f5+native+aotriton`); `$Variants` in `windows-test-all.ps1`: `native`/`miopen`/`bench` → `--rocm-conv
  native`/`miopen`/`miopen-benchmark`, `findfast` → `MIOPEN_FIND_MODE=FAST`, `aotriton`/`noaotriton` →
  `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`/`0` (Env über `windows-test.ps1 -EnvVars`). Unbekannte Variante =
  Abbruch vor jeder Installation. Jeder Lauf bekommt eine **eigene, leere MIOpen-DB + Kernel-Cache**
  (`.windows-test-cache\miopen\<label>`, `result.miopen_mb` = deren Größe danach), damit die Reihenfolge
  der Varianten nichts verfälscht. Drei warme Anfragen, die dritte wiederholt die zweite (eingeschwungen
  vs. neue Shapes). `bench-<venv>.txt` einmal je venv zwischen zwei Engines (`windows-test-env.py
  --bench`: torch-Config, CPU-Matmul/Conv mit 4 Threads, GPU-Conv bei wechselnden Längen mit MIOpen an/aus).
  Seit den neuen rocm_win-Standards (native + aotriton) holen `miopen` und `noaotriton`
  (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0`) das alte Verhalten zurück; `windows-test.ps1` prüft auf
  rocm_win `/health.rocm_aotriton` (= Wert aus `-EnvVars`, sonst `1`). `AMD-Test.bat` fährt den
  Bestätigungslauf `xtts,f5,moss,pocket,qwen-0.6b,qwen-1.7b,omnivoice,xtts+miopen,f5+noaotriton`
  (davor: die Variantenmatrix, Ergebnis in docs/claude/torch-compat.md › Tempo auf rocm_win);
  der Tester entpackt über den alten Ordner, die venvs bleiben. `windows-test.ps1` trägt ein UTF-8-BOM,
  sonst liest PS 5.1 die Umlaute der Testsätze als ANSI.
- **Eigener AMD-Rechner per ssh:** `tools/windows-test.sh --amd`, derselbe Ablauf auf einem **AMD-Windows-Rechner** (natives ROCm, `rocm_win`): Host `$AMD_PC`
  (Standard `amd-pc`), WoL über `AMD_PC_MAC`, Ordner `REMOTE_TEST_DIR` (Standard `C:/EchokrauttsTest`).
  Erwartet `detection.json` `backend=rocm_win`; ohne Engine-Angabe laufen **alle** (`xtts f5 moss pocket
  qwen-0.6b qwen-1.7b omnivoice`, je Gruppe eine eigene venv).
- GPU-Engines müssen `/health` `device=cuda` melden (HIP meldet sich als cuda) — ein stiller Rückfall
  auf die CPU (`engine.device_fallback`) wird so zum FAIL. MOSS und Pocket laufen absichtlich auf der CPU.
- **Voraussetzungen auf dem AMD-Rechner:** Radeon RX 7000/9000 (AMDs Windows-PyTorch-Liste), aktueller
  Adrenalin-Treiber, OpenSSH-Server mit Schlüssel und PowerShell als Standard-Shell (wie beim Gaming-PC,
  `private/streaming-pc` `steps/20-openssh.ps1`), ssh-Alias auf dem Mac. Platz: alle venv-Gruppen (auf rocm_win vier: dazu `.venv-cpu` für Pocket)
  mit ROCm-torch plus Modelle — grob geschätzt 60 GB, nicht gemessen.
- Gegen den NVIDIA-PC geprüft (`AMD_PC=gaming-pc REMOTE_TEST_DIR=E:/EchokrauttsTest … --amd --keep f5`):
  bricht wie gewollt mit „GPU detection chose 'cuda', expected 'rocm_win'“ ab. Ein Lauf auf echter
  AMD-Hardware steht aus.
