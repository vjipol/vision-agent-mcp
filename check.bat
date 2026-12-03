@echo off
rem ============================================================================
rem  vision-agent-mcp - diagnostics
rem  Prints server status and the resolved llama-server command.
rem  Starts nothing and changes nothing.
rem ============================================================================

setlocal
chcp 65001 >nul 2>&1
cd /d "%~dp0"

set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"

if not defined PY (
    echo [ERROR] Python not found in PATH.
    pause
    exit /b 1
)

%PY% -X utf8 scripts\check_config.py
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)

echo.
%PY% -X utf8 scripts\check_config.py --status
echo.
pause
endlocal