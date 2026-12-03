#!/usr/bin/env bash
# vision-agent-mcp — первоначальная настройка (POSIX)
set -euo pipefail

cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=python
fi

echo "=============================================="
echo "  vision-agent-mcp - настройка"
echo "=============================================="
echo

echo "[1/4] Python: $("$PY" --version 2>&1)"
echo "[2/4] Установка зависимостей..."
"$PY" -m pip install --upgrade pip >/dev/null 2>&1 || true
"$PY" -m pip install -r requirements.txt
"$PY" -m pip install pytest >/dev/null 2>&1 || true

echo "[3/4] Проверка config.yaml..."
"$PY" -X utf8 scripts/check_config.py

echo "[4/4] Подготовка тестовых изображений..."
"$PY" -X utf8 tests/make_test_images.py --out .vision/testdata >/dev/null 2>&1 || true
"$PY" -X utf8 bench/cases.py >/dev/null 2>&1 || true

echo
echo "Готово. Запуск MCP-сервера: ./run_mcp.sh"
echo
