"""MCP stdio handler + TOOL_REGISTRY с 6 инструментами.

Реализовано на API mcp 2.x (``mcp.server.mcpserver.MCPServer``). Схемы
инструментов выводятся из сигнатур обработчиков, поэтому TOOL_REGISTRY остаётся
единственным местом, где описаны имя, описание и функция инструмента.
"""

import asyncio
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

from .errors import VisionError
from .model_server import get_status, register_exit_handler
from .model_server import start_server as ms_start_server
from .orchestrator import process_image
from . import __version__


def _error_response(error: VisionError) -> dict[str, Any]:
    """Единый формат ошибки для всех инструментов."""
    return {"error": error.message, "code": error.code, **error.details}


def _run_tool(func, *args, **kwargs) -> dict[str, Any]:
    """Выполнить обработчик, превращая VisionError в JSON-ответ."""
    try:
        return func(*args, **kwargs)
        return func(*args, **kwargs)
    except VisionError as exc:
        return _error_response(exc)


async def _dispatch(func, *args, **kwargs) -> dict[str, Any]:
    """Выполнить блокирующий обработчик вне event loop."""
    return await asyncio.to_thread(_run_tool, func, *args, **kwargs)


# --- Обработчики инструментов ---


async def analyze_image(path: str) -> dict[str, Any]:
    """Общий анализ изображения: что изображено, ключевые элементы, их связи."""
    if not path:
        return {"error": "Missing 'path' parameter", "code": "invalid_arguments"}
    return await _dispatch(process_image, path, "analyze_image")


async def ocr_image(path: str) -> dict[str, Any]:
    """Извлечение всего текста с изображения (OCR)."""
    if not path:
        return {"error": "Missing 'path' parameter", "code": "invalid_arguments"}
    return await _dispatch(process_image, path, "ocr_image")


async def describe_image(path: str) -> dict[str, Any]:
    """Подробное описание сцены на естественном языке."""
    if not path:
        return {"error": "Missing 'path' parameter", "code": "invalid_arguments"}
    return await _dispatch(process_image, path, "describe_image")


async def extract_table(path: str, description: str = "") -> dict[str, Any]:
    """Извлечение табличных данных из скана или фото документа."""
    if not path:
        return {"error": "Missing 'path' parameter", "code": "invalid_arguments"}
    return await _dispatch(process_image, path, "extract_table", description=description)


async def server_status() -> dict[str, Any]:
    """Состояние llama-server без запуска (диагностика)."""
    return await _dispatch(get_status)


async def start_server(force_ram: bool = False, force_restart: bool = False) -> dict[str, Any]:
    """Явный старт или перезапуск модели."""
    return await _dispatch(ms_start_server, force_ram=force_ram, force_restart=force_restart)


# TOOL_REGISTRY — единственный источник правды о наборе инструментов.
# Чтобы добавить инструмент: напишите обработчик и впишите его сюда.
TOOL_REGISTRY: list[dict[str, Any]] = [
    {
        "name": "analyze_image",
        "description": "Общий анализ изображения: опиши содержимое, выдели ключевые элементы и их взаимосвязи.",
        "handler": analyze_image,
    },
    {
        "name": "ocr_image",
        "description": "Извлечение всего текста с изображения (OCR). Сканы, фото документов, скриншоты.",
        "handler": ocr_image,
    },
    {
        "name": "describe_image",
        "description": "Подробное описание сцены на естественном языке: объекты, цвета, композиция, атмосфера.",
        "handler": describe_image,
    },
    {
        "name": "extract_table",
        "description": "Извлечение табличных данных из скана или фото документа.",
        "handler": extract_table,
    },
    {
        "name": "server_status",
        "description": "Состояние llama-server без запуска:health, загруженная модель, файлы, команда запуска.",
        "handler": server_status,
    },
    {
        "name": "start_server",
        "description": "Явный старт или перезапуск модели.",
        "handler": start_server,
    },
]


class VisionAgentServer:
    """Обёртка над MCPServer, регистрирующая TOOL_REGISTRY."""

    def __init__(self) -> None:
        self.server = MCPServer(
            name="vision-agent-mcp",
            version=__version__,
            instructions=(
                "Локальный vision-агент на Qwen3VL. Передавайте абсолютный путь к файлу "
                "изображения. Изображения никуда не отправляются — обработка идёт на 127.0.0.1."
            ),
        )

        for spec in TOOL_REGISTRY:
            self.server.add_tool(
                spec["handler"],
                name=spec["name"],
                description=spec["description"],
                # Контракт результата — JSON в текстовом блоке (см. README).
                # Structured output выключен явно, чтобы поведение не зависело
                # от того, как SDK угадывает схему по аннотации dict[str, Any].
                structured_output=False,
            )

    def tool_names(self) -> list[str]:
        return [spec["name"] for spec in TOOL_REGISTRY]

    def run(self) -> None:
        register_exit_handler()
        self.server.run(transport="stdio")


_app: VisionAgentServer | None = None


def get_app() -> VisionAgentServer:
    """Экземпляр сервера (создаётся один раз на процесс)."""
    global _app
    if _app is None:
        _app = VisionAgentServer()
    return _app


def run_server() -> None:
    """Запустить MCP-сервер поверх stdio."""
    print("Vision Agent MCP: регистрация инструментов...", file=sys.stderr)
    get_app().run()


if __name__ == "__main__":
    run_server()
