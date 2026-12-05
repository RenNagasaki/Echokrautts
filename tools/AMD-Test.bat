@echo off
rem AMD test kit: lies at the kit root next to wrapper\ and tools\ (build-release-zip.py --amd-test-kit).
rem Installs and tests every engine in this folder, then leaves test-result.zip next to this file.
rem Each GPU engine also runs with settings variants (+native, +findfast, ...: windows-test-all.ps1),
rem so one tester run compares them; the list follows the 2026-12-06 rtf findings.
title EchokrauTTS AMD test
echo EchokrauTTS AMD test
echo.
echo Installs every TTS engine into this folder and tests it on your graphics card,
echo several times with different speed settings.
echo This can take two to three hours and needs roughly 60 GB of free space on this drive.
echo If you ran the previous test kit, extract this one over the same folder: the installed
echo engines are reused and nothing is downloaded twice.
echo Close the game first, so the test has the graphics card to itself.
echo When it is done, test-result.zip appears next to this file: please send it back.
echo It holds the test logs and your system details (Windows, CPU, RAM, graphics card);
echo folder paths in the logs can contain your Windows user name.
echo It is updated after every engine, so you can also send it if you stop early.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows-test-all.ps1" -ExpectBackend rocm_win -Pack ^
    -Engines "xtts,xtts+native,xtts+bench,xtts+findfast,xtts+native+aotriton,f5,f5+aotriton,f5+native+aotriton,pocket,qwen-1.7b,qwen-1.7b+native,qwen-1.7b+findfast,qwen-0.6b+native,omnivoice,omnivoice+native,omnivoice+native+aotriton"
echo.
pause
