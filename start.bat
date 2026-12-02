@echo off
rem One-click launcher for Windows (double click this file)
chcp 65001 >nul
cd /d "%~dp0"
title XingLin AI - starting
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" %*
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="0" goto done
if "%RC%"=="1" goto stopped
echo Failed. Exit code: %RC%
goto done
:stopped
echo Service stopped.
:done
echo Press any key to close this window.
pause >nul
