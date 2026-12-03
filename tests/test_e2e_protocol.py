"""Протокольный E2E: реальный MCP-клиент общается с сервером по stdio.

Модель не загружается — вместо неё поднимается заглушка llama-server, поэтому
тест проверяет весь путь MCP: handshake, tools/list, tools/call, формат ответа.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.stub_llama_server import StubLlamaServer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = PROJECT_ROOT / "scripts" / "run_mcp_server.py"
TIMEOUT_SEC = 120


@pytest.fixture(scope="module")
def stub_server():
    with StubLlamaServer(port=0) as server:
        yield server


def with_session(check, stub_server, state_dir):
    """Поднять MCP-сервер, выполнить проверку и вернуть её результат.

    pytest-asyncio здесь не нужен: сессия живёт внутри одного asyncio.run,
    а каждый тест запускает сервер заново — это проверяет и холодный старт.
    """

    async def main():
        env = dict(os.environ)
        env.update(
            {
                "VAM_PORT": str(stub_server.port),
                "VAM_STATE_DIR": str(state_dir),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONPATH": str(PROJECT_ROOT),
            }
        )

        params = StdioServerParameters(
            command=sys.executable,
            args=["-X", "utf8", str(SERVER_SCRIPT)],
            env=env,
            cwd=str(PROJECT_ROOT),
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                session.read_timeout_seconds = TIMEOUT_SEC
                return await check(session)

    return asyncio.run(main())


async def call_json(session, name, arguments=None):
    """Вызвать инструмент и разобрать JSON из текстового блока."""
    result = await session.call_tool(name, arguments or {})
    return json.loads(result.content[0].text)


def test_handshake_reports_server_name(stub_server, tmp_path):
    async def check(session):
        return await session.initialize()

    result = with_session(check, stub_server, tmp_path / "a")

    assert result.server_info.name == "vision-agent-mcp"
    assert result.server_info.version
    assert result.capabilities.tools is not None


def test_tools_list_contains_all_six(stub_server, tmp_path):
    async def check(session):
        await session.initialize()
        return {tool.name for tool in (await session.list_tools()).tools}

    names = with_session(check, stub_server, tmp_path / "b")

    assert names == {
        "analyze_image",
        "ocr_image",
        "describe_image",
        "extract_table",
        "server_status",
        "start_server",
    }


def test_tool_schema_exposed_on_wire(stub_server, tmp_path):
    async def check(session):
        await session.initialize()
        return {tool.name: tool.input_schema for tool in (await session.list_tools()).tools}

    schemas = with_session(check, stub_server, tmp_path / "c")

    assert schemas["analyze_image"]["required"] == ["path"]
    assert schemas["extract_table"]["required"] == ["path"]
    assert schemas["start_server"].get("required", []) == []


def test_server_status_reports_running_model(stub_server, tmp_path):
    async def check(session):
        await session.initialize()
        return await call_json(session, "server_status")

    payload = with_session(check, stub_server, tmp_path / "d")

    assert payload["running"] is True
    assert payload["reachable"] is True
    assert payload["port"] == stub_server.port
    assert "Qwen3VL" in payload["model_loaded"]


def test_analyze_image_end_to_end(stub_server, tmp_path, sample_image):
    async def check(session):
        await session.initialize()
        return await call_json(session, "analyze_image", {"path": sample_image})

    payload = with_session(check, stub_server, tmp_path / "e")

    assert payload["key_elements"] == ["API Gateway", "Auth Service", "PostgreSQL", "Message Broker"]
    assert payload["confidence"] == "high"
    assert payload["cache_hit"] is False
    assert payload["total_prompt_tokens"] == 1180
    assert payload["gen_tps"] > 0


def test_ocr_image_end_to_end(stub_server, tmp_path, sample_image):
    async def check(session):
        await session.initialize()
        return await call_json(session, "ocr_image", {"path": sample_image})

    payload = with_session(check, stub_server, tmp_path / "f")

    assert "ИНВОЙС" in payload["text"]
    assert payload["language_detected"] == "ru"


def test_describe_image_end_to_end(stub_server, tmp_path, sample_image):
    async def check(session):
        await session.initialize()
        return await call_json(session, "describe_image", {"path": sample_image})

    payload = with_session(check, stub_server, tmp_path / "g")

    assert "тротуар" in payload["description"]
    assert "urban" in payload["tags"]


def test_extract_table_end_to_end(stub_server, tmp_path, sample_image):
    async def check(session):
        await session.initialize()
        return await call_json(
            session,
            "extract_table",
            {"path": sample_image, "description": "Наименование, Цена"},
        )

    payload = with_session(check, stub_server, tmp_path / "h")

    assert payload["rows_extracted"] == 2
    assert payload["table"][1]["Цена"] == "3200 ₽"


def test_cache_hit_on_repeat_call(stub_server, tmp_path, sample_image):
    async def check(session):
        await session.initialize()
        first = await call_json(session, "analyze_image", {"path": sample_image})
        second = await call_json(session, "analyze_image", {"path": sample_image})
        return first, second

    first, second = with_session(check, stub_server, tmp_path / "i")

    assert first["cache_hit"] is False
    assert second["cache_hit"] is True


def test_missing_file_returns_structured_error(stub_server, tmp_path):
    missing = str(tmp_path / "нет.png")

    async def check(session):
        await session.initialize()
        return await call_json(session, "analyze_image", {"path": missing})

    payload = with_session(check, stub_server, tmp_path / "j")

    assert payload["code"] == "image_read_error"
    assert payload["path"] == missing


def test_missing_argument_rejected_by_protocol(stub_server, tmp_path):
    async def check(session):
        await session.initialize()
        result = await session.call_tool("describe_image", {})
        return result.is_error, result.content[0].text

    is_error, text = with_session(check, stub_server, tmp_path / "k")

    assert is_error is True
    assert "path" in text


def test_unknown_tool_is_rejected_by_protocol(stub_server, tmp_path):
    async def check(session):
        await session.initialize()
        result = await session.call_tool("нет_такого_инструмента", {})
        return result.is_error, result.content[0].text

    is_error, text = with_session(check, stub_server, tmp_path / "l")

    assert is_error is True
    assert "нет_такого_инструмента" in text


def test_run_log_written_to_state_dir(stub_server, tmp_path, sample_image):
    state_dir = tmp_path / "state"

    async def check(session):
        await session.initialize()
        await call_json(session, "ocr_image", {"path": sample_image})

    with_session(check, stub_server, state_dir)

    entries = [
        json.loads(line)
        for line in (state_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(entry["tool"] == "ocr_image" for entry in entries)


def test_start_server_reuses_healthy_endpoint(stub_server, tmp_path):
    """При живом сервере на порту старт не должен ничего перезапускать."""

    async def check(session):
        await session.initialize()
        return await call_json(session, "start_server", {"force_ram": False, "force_restart": False})

    payload = with_session(check, stub_server, tmp_path / "m")

    assert payload["running"] is True
    assert payload["mode"] == "health_only"
