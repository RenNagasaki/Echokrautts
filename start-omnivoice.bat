@echo off
rem ============================================================================
rem  Echokrautts - One-Click-Starter (Windows) - OmniVoice-Backend
rem  Doppelklick startet den Wrapper mit dem OmniVoice-Backend: holt uv ->
rem  installiert beim ersten Mal alles (Python, GPU-Erkennung, Abhaengigkeiten,
rem  Modelle) -> serviert. Braucht eine NVIDIA-Grafikkarte (AMD/ROCm experimentell).
rem  OmniVoice ist mehrsprachig (Sprache pro Request); optionale Argumente
rem  (z.B. --language en oder --omnivoice-steps 8, 16 oder 32) werden durchgereicht.
rem  Weniger Schritte = schneller, mehr Schritte = langsamer (Standard 16).
rem ============================================================================
setlocal
cd /d "%~dp0wrapper"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "bootstrap\install_win.ps1" --start --tts-backend omnivoice %*
set "EXITCODE=%ERRORLEVEL%"

echo.
echo === Echokrautts beendet (Exit %EXITCODE%) ===
pause
exit /b %EXITCODE%
