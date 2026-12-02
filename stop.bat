@echo off
rem Stop the API service (Neo4j keeps running)
chcp 65001 >nul
cd /d "%~dp0"
title XingLin AI - stop
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop.ps1" %*
echo.
pause >nul
