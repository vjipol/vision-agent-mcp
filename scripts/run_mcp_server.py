#!/usr/bin/env python3
"""Точка входа для MCP-сервера vision-agent с stdio транспортом.

Запуск:
    python -X utf8 scripts\\run_mcp_server.py
"""

import asyncio  # noqa: F401 — импортируется ради единообразия зависимостей
import sys
from pathlib import Path

# Корень проекта в путь, чтобы пакет vision_agent находился без установки
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_agent.server import run_server  # noqa: E402


def main() -> None:
    """Запуск MCP-сервера."""
    run_server()


if __name__ == "__main__":
    main()
