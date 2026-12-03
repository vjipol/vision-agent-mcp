"""Заглушка llama-server для тестов протокола MCP.

Реализует минимальный набор эндпоинтов (/health, /props, /completion), который
использует агент. Никаких моделей — только корректные формы ответа.

Запуск отдельно:
    python -X utf8 tests\\stub_llama_server.py --port 8099
"""

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL_PATH = "Qwen3VL-4B-Thinking-Q4_K_M.gguf"

_ANSWERS = {
    "analyze": {
        "analysis": "На изображении архитектурная схема микросервисов с четырьмя сервисами.",
        "key_elements": ["API Gateway", "Auth Service", "PostgreSQL", "Message Broker"],
        "confidence": "high",
    },
    "describe": {
        "description": "Уличная сцена в вечернее время: тротуар, витрины магазинов, тёплый свет фонарей.",
        "tags": ["urban", "evening", "street"],
    },
    "table": {
        "table": [
            {"Наименование": "Товар А", "Цена": "1500 ₽", "Количество": "10"},
            {"Наименование": "Товар Б", "Цена": "3200 ₽", "Количество": "5"},
        ]
    },
    "ocr": "ИНВОЙС №12345\nДата: 01.01.2026\nПоставщик: ООО \"Компания\"\nСумма: 31000 ₽",
}


def build_answer(prompt: str) -> str:
    """Ответ заглушки, подходящий под тип промпта."""
    lowered = prompt.lower()

    if "без json" in lowered:
        # Упрощённый промпт final_fallback — ждём обычный текст.
        return "Упрощённое описание: на изображении видна схема с четырьмя блоками."

    if "табличные данные" in lowered:
        return f"```json\n{json.dumps(_ANSWERS['table'], ensure_ascii=False)}\n```"

    if "извлеки весь текст" in lowered:
        return _ANSWERS["ocr"]

    if "описание сцены" in lowered or "опиши сцену" in lowered:
        return f"```json\n{json.dumps(_ANSWERS['describe'], ensure_ascii=False)}\n```"

    if "проанализируй" in lowered:
        return f"```json\n{json.dumps(_ANSWERS['analyze'], ensure_ascii=False)}\n```"

    return "Ответ заглушки: изображение обработано."


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # noqa: A003 — глушим шум в выводе тестов
        pass

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802 — имя задано базовым классом
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/props":
            self._send(
                200,
                {
                    "model_path": self.server.model_path,
                    "modalities": ["vision", "text"],
                    "total_slots": 1,
                    "chat_template": "stub",
                },
            )
        else:
            self._send(404, {"error": "not found"})


    def do_POST(self):  # noqa: N802 — имя задано базовым классом
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid json"})
            return

        text, has_image = _extract_text_and_image(request)
        if not has_image:
            # Настоящий llama-server тоже не станет отвечать без картинки —
            # лучше поймать это здесь, чем получать «изображения нет».
            self._send(400, {"error": "no image provided"})
            return

        content = build_answer(text)
        self._send(200, _completion_response(content))


def _completion_response(content: str, finish_reason: str = "stop") -> dict:
    """Ответ в форме OpenAI Chat Completions."""
    return {
        "id": "stub-completion",
        "object": "chat.completion",
        "model": "stub",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": "размышления заглушки",
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 1180,
            "completion_tokens": 96,
            "total_tokens": 1276,
        },
    }


def _extract_text_and_image(request: dict) -> tuple[str, bool]:
    """Собрать текст запроса и проверить, что картинка приложена."""
    parts: list[str] = []
    has_image = False

    for message in request.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        for part in content or []:
            if part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                has_image = True

    return "\n".join(parts), has_image


class StubLlamaServer:
    """HTTP-сервер-заглушка, живущий в фоновом потоке."""

    def __init__(self, port: int = 0, model_path: str = DEFAULT_MODEL_PATH):
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self._httpd.model_path = model_path
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    def start(self) -> "StubLlamaServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=5)

    def __enter__(self) -> "StubLlamaServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Заглушка llama-server для тестов")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()

    server = StubLlamaServer(port=args.port)
    print(f"stub llama-server on http://127.0.0.1:{server.port}", flush=True)
    server.start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
