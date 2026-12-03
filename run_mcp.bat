@echo off
rem ============================================================================
rem  vision-agent-mcp - MCP server launcher (stdio transport)
rem
rem  IMPORTANT: the MCP protocol travels over stdout, so this script must not
rem  write ANYTHING to stdout. Every diagnostic goes to stderr (>&2).
rem
rem  This file is ASCII-only on purpose: cmd.exe reads .bat in the system OEM
rem  codepage, so non-ASCII characters would be parsed as commands.
rem  All Russian text is emitted by Python, which runs with -X utf8.
rem ============================================================================

setlocal
chcp 65001 >nul 2>&1
cd /d "%~dp0"

set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"

if not defined PY (
    echo [vision-agent] Python not found in PATH. Install Python 3.10+ or run setup.bat.>&2
    exit /b 1
)

%PY% -c "import mcp, requests, yaml, PIL" >nul 2>&1
if errorlevel 1 (
    echo [vision-agent] Missing dependencies: mcp, requests, PyYAML, Pillow.>&2
    echo [vision-agent] Run setup.bat first.>&2
    exit /b 1
)

rem -X utf8 is required: without it Cyrillic in paths and replies breaks.
%PY% -X utf8 scripts\run_mcp_server.py
set "EXITCODE=%ERRORLEVEL%"

if not "%EXITCODE%"=="0" echo [vision-agent] Server exited with code %EXITCODE%>&2

endlocal & exit /b %EXITCODE%
