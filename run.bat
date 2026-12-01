@echo off
REM Windows one-click: installs deps (first run) and starts Pramana-Ayur on http://localhost:8000
cd /d %~dp0
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate
pip install -q -r requirements.txt
set PRAMANA_LLM=auto
python -m pramana --port 8000
