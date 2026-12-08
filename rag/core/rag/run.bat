@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
python -B -u chunker.py
pause
