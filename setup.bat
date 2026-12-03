@echo off
rem ============================================================================
rem  vision-agent-mcp - first-time setup
rem  Fetches model weights + llama-server runtime, installs dependencies,
rem  prepares benchmark images. Safe to run more than once.
rem  ASCII-only by design (see run_mcp.bat).
rem ============================================================================

setlocal
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo.
echo ==============================================
echo   vision-agent-mcp - setup
echo ==============================================
echo.

set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"

if not defined PY (
    echo [ERROR] Python not found in PATH. Install Python 3.10+ and retry.
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('%PY% --version 2^>^&1') do set "PYVER=%%v"
echo [1/5] Python %PYVER%

rem --- Model weights and llama-server runtime -------------------------------
rem Not stored in git: each file exceeds GitHub's 100 MB limit. fetch_deps.py
rem restores them and verifies SHA-256 from deps/manifest.json. It uses only
rem the standard library, so it runs before pip install.
echo [2/5] Checking model weights and runtime...
%PY% -X utf8 scripts\fetch_deps.py --verify >nul 2>&1
if errorlevel 1 (
    echo       Missing files - downloading, this may take a while...
    %PY% -X utf8 scripts\fetch_deps.py
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to fetch model weights or runtime.
        echo         Check your internet connection and try again.
        echo         For a machine without an NVIDIA GPU:
        echo             %PY% -X utf8 scripts\fetch_deps.py --runtime cpu
        echo.
        pause
        exit /b 1
    )
) else (
    echo       Model and runtime are in place.
)

echo [3/5] Installing dependencies...
%PY% -m pip install --upgrade pip >nul 2>&1
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)
%PY% -m pip install pytest >nul 2>&1

echo [4/5] Checking config.yaml...
%PY% -X utf8 scripts\check_config.py
if errorlevel 1 (
    echo.
    echo [ERROR] Configuration check failed.
    pause
    exit /b 1
)

echo [5/5] Preparing test images...
%PY% -X utf8 tests\make_test_images.py --out .vision\testdata
if errorlevel 1 %PY% -X utf8 bench\cases.py

echo.
echo ==============================================
echo   Ready
echo ==============================================
echo.
echo   Start MCP server:      run_mcp.bat
echo   Start model manually:  scripts\start_server.ps1
echo   Diagnostics:           check.bat
echo   Verify dependencies:   %PY% -X utf8 scripts\fetch_deps.py --verify
echo   Run tests:             %PY% -X utf8 -m pytest
echo.
echo   Client configs:        MCP_CLIENTS.md
echo.
pause
endlocal
