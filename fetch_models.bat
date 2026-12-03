@echo off
rem ============================================================================
rem  vision-agent-mcp - download model weights from deps/manifest.json
rem  Run right after git clone. Verifies SHA-256 of every file.
rem ============================================================================

setlocal
chcp 65001 >nul 2>&1
cd /d "%~dp0"

set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"

if not defined PY (
    echo [vision-agent] Python not found in PATH. Install Python 3.10+.>&2
    exit /b 1
)

%PY% -X utf8 scripts\fetch_deps.py --model
endlocal
