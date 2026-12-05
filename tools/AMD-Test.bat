@echo off
rem AMD test kit: lies at the kit root next to wrapper\ and tools\ (build-release-zip.py --amd-test-kit).
rem Installs and tests every engine in this folder, then leaves test-result.zip next to this file.
title EchokrauTTS AMD test
echo EchokrauTTS AMD test
echo.
echo Installs every TTS engine into this folder and tests it on your graphics card.
echo This can take an hour or more and needs roughly 60 GB of free space on this drive.
echo Close the game first, so the test has the graphics card to itself.
echo When it is done, test-result.zip appears next to this file: please send it back.
echo It holds the test logs and your system details (Windows, CPU, RAM, graphics card);
echo folder paths in the logs can contain your Windows user name.
echo It is updated after every engine, so you can also send it if you stop early.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows-test-all.ps1" -ExpectBackend rocm_win -Pack
echo.
pause
