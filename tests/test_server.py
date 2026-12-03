"""Тесты MCP-слоя: реестр инструментов, схемы, обработчики, формат ошибок."""

import asyncio
import json

import pytest

from vision_agent import server as server_module
from vision_agent.errors import ImageReadError
from vision_agent.server import TOOL_REGISTRY, VisionAgentServer, get_app

EXPECTED_TOOLS = {
    "analyze_image",
    "ocr_image",
    "describe_image",
    "extract_table",
    "server_status",
    "start_server",
}


def run(coro):
    return asyncio.run(coro)


def call(name, arguments=None):
    """Вызвать инструмент через MCPServer и вернуть разобранный JSON."""
    app = get_app()
    result = run(app.server.call_tool(name, arguments or {}))
    payload = json.loads(result.content[0].text)
    return payload, result


class TestRegistry:
    def test_all_documented_tools_registered(self):
        assert {spec["name"] for spec in TOOL_REGISTRY} == EXPECTED_TOOLS

    def test_every_entry_has_handler_and_description(self):
        for spec in TOOL_REGISTRY:
            assert callable(spec["handler"]), spec["name"]
            assert spec["description"].strip(), spec["name"]

    def test_no_duplicate_names(self):
        names = [spec["name"] for spec in TOOL_REGISTRY]
        assert len(names) == len(set(names))

    def test_app_is_singleton(self):
        assert get_app() is get_app()

    def test_get_app_listens_to_registry(self):
        assert set(get_app().tool_names()) == EXPECTED_TOOLS


class TestToolSchemas:
    @pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
    def test_tool_exposed_with_schema(self, name):
        tools = {t.name: t for t in run(get_app().server.list_tools())}

        assert name in tools
        assert tools[name].input_schema["type"] == "object"
        assert tools[name].description.strip()

    def test_image_tools_require_path(self):
        tools = {t.name: t for t in run(get_app().server.list_tools())}

        for name in ("analyze_image", "ocr_image", "describe_image", "extract_table"):
            assert tools[name].input_schema["required"] == ["path"], name

    def test_start_server_flags_are_optional_with_defaults(self):
        """Флаги перезапуска необязательны — иначе клиент обязан передавать оба."""
        tools = {t.name: t for t in run(get_app().server.list_tools())}
        schema = tools["start_server"].input_schema

        assert schema.get("required", []) == []
        assert schema["properties"]["force_ram"]["default"] is False
        assert schema["properties"]["force_restart"]["default"] is False

    def test_extract_table_description_is_optional(self):
        tools = {t.name: t for t in run(get_app().server.list_tools())}
        schema = tools["extract_table"].input_schema

        assert schema["required"] == ["path"]
        assert schema["properties"]["description"]["default"] == ""


class TestHandlers:
    @pytest.fixture(autouse=True)
    def mock_pipeline(self, monkeypatch):
        captured = {}

        def fake_process(path, tool_name, description=""):
            captured["path"] = path
            captured["tool_name"] = tool_name
            captured["description"] = description
            return {"image_path": path, "content": f"результат {tool_name}", "tool": tool_name}

        monkeypatch.setattr(server_module, "process_image", fake_process)
        return captured

    def test_analyze_image(self, mock_pipeline):
        payload, _ = call("analyze_image", {"path": "C:/img/a.png"})

        assert payload["tool"] == "analyze_image"
        assert mock_pipeline["tool_name"] == "analyze_image"

    def test_ocr_image(self, mock_pipeline):
        payload, _ = call("ocr_image", {"path": "C:/img/a.png"})

        assert payload["tool"] == "ocr_image"

    def test_describe_image(self, mock_pipeline):
        payload, _ = call("describe_image", {"path": "C:/img/a.png"})

        assert payload["tool"] == "describe_image"

    def test_extract_table_passes_description(self, mock_pipeline):
        payload, _ = call(
            "extract_table", {"path": "C:/img/a.png", "description": "Наименование, Цена"}
        )

        assert mock_pipeline["description"] == "Наименование, Цена"

    def test_missing_path_is_rejected_by_schema(self):
        """Обязательный аргумент проверяет сама схема, до вызова обработчика."""
        with pytest.raises(Exception) as exc:
            call("analyze_image", {})

        assert "path" in str(exc.value)

    def test_empty_path_returns_structured_error(self, mock_pipeline):
        """Пустая строка проходит схему — её ловит обработчик."""
        payload, _ = call("analyze_image", {"path": ""})

        assert payload["code"] == "invalid_arguments"


class TestErrorMapping:
    def test_vision_error_becomes_json_payload(self, monkeypatch):
        def boom(path, tool_name, description=""):
            raise ImageReadError(path, "file not found")

        monkeypatch.setattr(server_module, "process_image", boom)

        payload, _ = call("analyze_image", {"path": "C:/нет.png"})

        assert payload["code"] == "image_read_error"
        assert payload["path"] == "C:/нет.png"

    def test_start_server_error_reported(self, monkeypatch):
        from vision_agent.errors import BinaryMissingError

        def boom(**kwargs):
            raise BinaryMissingError(r"C:\llama\llama-server.exe")

        monkeypatch.setattr(server_module, "ms_start_server", boom)

        payload, _ = call("start_server", {})

        assert payload["code"] == "binary_missing"


class TestResultContract:
    def test_result_is_json_in_text_block(self):
        """Контракт из README: полезная нагрузка — JSON в текстовом блоке."""
        payload, result = call("server_status")

        assert payload["port"] == 8081
        assert result.is_error is False
        assert result.content[0].type == "text"
        assert json.loads(result.content[0].text)["port"] == 8081
