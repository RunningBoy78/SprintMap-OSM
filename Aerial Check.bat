@echo off
cd /d "%~dp0"
title Aerial photo check
.venv\Scripts\python.exe tool\aerial_check.py
pause
