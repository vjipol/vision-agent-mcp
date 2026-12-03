"""E2E на реальной модели Qwen3VL.

Тяжёлый тест: поднимает настоящий llama-server с Qwen3VL (~3 ГБ VRAM), поэтому
по умолчанию пропускается. Запуск:

    VAM_RUN_REAL_TESTS=1 python -X utf8 -m pytest tests\\test_e2e_real_model.py -v -s

Перед запуском сгенерируйте изображения:
    python -X utf8 tests\\make_test_images.py --out .vision\\testdata
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = PROJECT_ROOT / "scripts" / "run_mcp_server.py"
TESTDATA = PROJECT_ROOT / ".vision" / "testdata"
STATE_DIR = PROJECT_ROOT / ".vision" / "e2e-real"

# Первая загрузка модели занимает минуты, плюс время на генерацию.
FIRST_CALL_TIMEOUT_SEC = 900
CALL_TIMEOUT_SEC = 600

pytestmark = pytest.mark.skipif(
    os.environ.get("VAM_RUN_REAL_TESTS") != "1",
    reason="Требуется реальная модель: установите VAM_RUN_REAL_TESTS=1",
)


@pytest.fixture(scope="module", autouse=True)
def testdata():
    missing = [name for name in ("document.png", "table.png", "scene.png") if not (TESTDATA / name).exists()]
    if missing:
        pytest.skip(f"Нет тестовых изображений ({missing}). Запустите tests\\make_test_images.py")
    return TESTDATA


def with_session(check):
    """Поднять MCP-сервер против реального llama-server и выполнить проверку."""

    async def main():
        env = dict(os.environ)
        env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT_ROOT)})
        env.pop("VAM_PORT", None)
        env.pop("VAM_STATE_DIR", None)

        params = StdioServerParameters(
            command=sys.executable,
            args=["-X", "utf8", str(SERVER_SCRIPT)],
            env=env,
            cwd=str(PROJECT_ROOT),
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await check(session)

    return asyncio.run(main())


async def call_tool(session, name, arguments, timeout=CALL_TIMEOUT_SEC):
    result = await session.call_tool(name, arguments, read_timeout_seconds=timeout)
    assert not result.is_error, f"{name} вернул ошибку: {result.content[0].text}"
    return json.loads(result.content[0].text)


def test_model_autostarts_and_answers(testdata):
    """Главный сценарий: сервера нет — агент поднимает его сам и отвечает."""
    document = str(testdata / "document.png")

    async def check(session):
        before = await call_tool(session, "server_status", {})
        started = time.time()
        payload = await call_tool(
            session, "ocr_image", {"path": document}, timeout=FIRST_CALL_TIMEOUT_SEC
        )
        after = await call_tool(session, "server_status", {})
        return before, payload, after, time.time() - started

    before, payload, after, elapsed = with_session(check)

    print(f"\n[автостарт + OCR] {elapsed:.1f} с")
    print(f"  до:    running={before['running']} mode={before['mode']}")
    print(f"  после: running={after['running']} mode={after['mode']}")
    print(f"  текст: {payload['text']!r}")
    print(
        f"  токены: prompt={payload['total_prompt_tokens']} "
        f"completion={payload['total_completion_tokens']} "
        f"prompt_tps={payload['prompt_tps']} gen_tps={payload['gen_tps']}"
    )
    print(f"  confidence={payload['confidence']} cache_hit={payload['cache_hit']}")

    assert before["running"] is False, "Модель не должна быть поднята заранее"
    assert after["running"] is True
    assert after["mode"] in ("started_gpu", "started_ram")
    assert "Qwen3VL" in (after["model_loaded"] or "")
    assert payload["language_detected"] == "ru"

    # OCR обязан вытащить ключевые поля счёта.
    text = payload["text"]
    assert "12345" in text
    assert "7701234567" in text
    assert "31 000" in text or "31000" in text


def test_extract_table_on_real_model(testdata):
    async def check(session):
        return await call_tool(session, "extract_table", {"path": str(testdata / "table.png")})

    payload = with_session(check)

    print(f"\n[extract_table] {payload['wall_time_sec']} с, строк: {payload['rows_extracted']}")
    print(f"  {json.dumps(payload['table'], ensure_ascii=False)[:400]}")

    assert payload["rows_extracted"] >= 3
    flat = json.dumps(payload["table"], ensure_ascii=False)
    assert "Товар" in flat


def test_describe_image_on_real_model(testdata):
    async def check(session):
        return await call_tool(session, "describe_image", {"path": str(testdata / "scene.png")})

    payload = with_session(check)

    print(f"\n[describe_image] {payload['wall_time_sec']} с")
    print(f"  описание: {payload['description'][:300]}")
    print(f"  теги: {payload['tags']}")

    assert len(payload["description"]) > 30
    assert isinstance(payload["tags"], list)


def test_analyze_image_on_real_model(testdata):
    async def check(session):
        return await call_tool(session, "analyze_image", {"path": str(testdata / "scene.png")})

    payload = with_session(check)

    print(f"\n[analyze_image] {payload['wall_time_sec']} с")
    print(f"  анализ: {payload['analysis'][:300]}")
    print(f"  элементы: {payload['key_elements']}")
    print(f"  confidence={payload['confidence']} final_fallback={payload['final_fallback']}")

    assert payload["analysis"]
    assert isinstance(payload["key_elements"], list)


def test_cache_hit_on_real_model(testdata):
    async def check(session):
        first = await call_tool(session, "describe_image", {"path": str(testdata / "scene.png")})
        second = await call_tool(session, "describe_image", {"path": str(testdata / "scene.png")})
        return first, second

    first, second = with_session(check)

    print(f"\n[кэш] первый {first['wall_time_sec']} с, второй {second['wall_time_sec']} с")

    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert second["content"] == first["content"]
