#!/usr/bin/env bash
# vision-agent-mcp — скачать веса модели из deps/manifest.json.
# Запуск сразу после git clone; каждый файл проверяется по SHA-256.
set -euo pipefail
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
"$PY" -X utf8 scripts/fetch_deps.py --model
