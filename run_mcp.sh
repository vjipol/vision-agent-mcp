#!/usr/bin/env bash
# vision-agent-mcp — запуск MCP-сервера (stdio)
#
# Аналог run_mcp.bat. Протокол MCP идёт через stdout, поэтому весь
# диагностический вывод уходит в stderr.
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    if command -v python >/dev/null 2>&1; then
        PY=python
    else
        echo "[vision-agent] Python не найден. Установите 3.10+ или запустите setup.sh" >&2
        exit 1
    fi
else
    PY=python3
fi

if ! "$PY" -c "import mcp, requests, yaml, PIL" >/dev/null 2>&1; then
    echo "[vision-agent] Не хватает зависимостей: mcp, requests, PyYAML, Pillow." >&2
    echo "[vision-agent] Запустите setup.sh" >&2
    exit 1
fi

export PYTHONIOENCODING=utf-8
# -X utf8 обязателен: без него кириллица в путях и ответах ломается.
exec "$PY" -X utf8 scripts/run_mcp_server.py
