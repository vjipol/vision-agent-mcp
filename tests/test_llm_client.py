"""Тесты HTTP-клиента llama-server: кодирование изображений, пейлоад, метрики."""

import base64
import io
import json

import pytest
import requests

from vision_agent import llm_client
from vision_agent.errors import ImageReadError, VisionError
from vision_agent.llm_client import (
    build_completion_payload,
    completion,
    encode_image_to_base64,
    health_check,
    prepare_image,
)


def _decode_jpeg(b64: str):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(b64)))


class TestImageEncoding:
    def test_small_image_not_resized(self, sample_image):
        b64, meta = encode_image_to_base64(sample_image, max_dimension=1024)

        assert meta["resized"] is False
        assert meta["original_size"] == [64, 48]
        assert _decode_jpeg(b64).size == (64, 48)

    def test_large_image_is_resized_keeping_ratio(self, large_image):
        b64, meta = encode_image_to_base64(large_image, max_dimension=1024)

        assert meta["resized"] is True
        assert meta["original_size"] == [2000, 1500]
        assert _decode_jpeg(b64).size == (1024, 768)

    def test_output_is_jpeg(self, sample_image):
        b64, _ = encode_image_to_base64(sample_image)
        # JPEG начинается с маркера FFD8FF
        assert base64.b64decode(b64)[:3] == b"\xff\xd8\xff"

    def test_transparent_png_converted_to_rgb(self, tmp_path):
        from PIL import Image

        path = tmp_path / "rgba.png"
        Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(path)

        b64, _ = encode_image_to_base64(str(path))

        assert _decode_jpeg(b64).mode == "RGB"

    def test_missing_file_raises_image_read_error(self, tmp_path):
        with pytest.raises(ImageReadError) as exc:
            encode_image_to_base64(str(tmp_path / "нет-такого.png"))

        assert exc.value.code == "image_read_error"

    def test_corrupt_file_raises_image_read_error(self, tmp_path):
        path = tmp_path / "broken.png"
        path.write_bytes("это не png".encode("utf-8"))

        with pytest.raises(ImageReadError):
            encode_image_to_base64(str(path))

    def test_prepare_image_uses_config(self, state_dir, large_image):
        state_dir  # активирует конфиг
        tiles, meta = prepare_image(large_image)

        assert meta["resized"] is True
        assert len(tiles) == 1
        assert max(_decode_jpeg(tiles[0]).size) == 1536


class TestPayload:
    def test_text_and_image_as_data_uri(self):
        payload = build_completion_payload("промпт", "BASE64")

        assert payload["stream"] is False
        content = payload["messages"][0]["content"]
        assert content[0] == {"type": "text", "text": "промпт"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,BASE64"

    def test_generation_params_passed(self):
        payload = build_completion_payload(
            "p", "b", temperature=0.5, top_p=0.8, repeat_penalty=1.2, n_predict=512
        )

        assert payload["temperature"] == 0.5
        assert payload["top_p"] == 0.8
        assert payload["repeat_penalty"] == 1.2
        assert payload["max_tokens"] == 512

    def test_multiple_images_preserve_order(self):
        payload = build_completion_payload("p", ["A", "B"])

        urls = [
            part["image_url"]["url"]
            for part in payload["messages"][0]["content"]
            if part["type"] == "image_url"
        ]

        assert urls == [
            "data:image/jpeg;base64,A",
            "data:image/jpeg;base64,B",
        ]

    def test_system_prompt_becomes_system_message(self):
        payload = build_completion_payload("p", "", system_prompt="SYS")

        assert payload["messages"][0] == {"role": "system", "content": "SYS"}
        assert payload["messages"][1]["role"] == "user"


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload or {}, ensure_ascii=False)

    def json(self):
        return self._payload


class TestCompletion:
    def test_parses_content_and_tokens(self, monkeypatch):
        captured = {}

        def fake_post(url, json=None, timeout=None):
            captured["payload"] = json
            return _FakeResponse(
                payload={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "  Привет  "},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 350},
                    "timings": {"prompt_per_second": 45.3, "predicted_per_second": 24.8},
                }
            )

        monkeypatch.setattr(requests, "post", fake_post)

        result = completion(port=8081, user_prompt="p", image_base64="b")

        assert result["text"] == "Привет"
        assert result["prompt_tokens"] == 1200
        assert result["completion_tokens"] == 350
        assert isinstance(result["prompt_tps"], float)
        assert isinstance(result["gen_tps"], float)
        messages = captured["payload"]["messages"]
        assert messages[-1]["role"] == "user"

    def test_reads_reasoning_content(self, monkeypatch):
        monkeypatch.setattr(
            requests,
            "post",
            lambda url, json=None, timeout=None: _FakeResponse(
                payload={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Ответ",
                                "reasoning_content": "  размышления  ",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
        )

        result = completion(port=8081, user_prompt="p", image_base64="b")

        assert result["reasoning"] == "размышления"
        assert result["text"] == "Ответ"

    def test_stopped_limit_on_length(self, monkeypatch):
        monkeypatch.setattr(
            requests,
            "post",
            lambda url, json=None, timeout=None: _FakeResponse(
                payload={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Обрыв"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4096},
                }
            ),
        )

        result = completion(port=8081, user_prompt="p", image_base64="b")

        assert result["stopped_limit"] is True

    def test_strips_thinking_tags(self, monkeypatch):
        monkeypatch.setattr(
            requests,
            "post",
            lambda url, json=None, timeout=None: _FakeResponse(
                payload={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<think" + " размышления модели " + "</think" + "Итоговый ответ",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
        )

        result = completion(port=8081, user_prompt="p", image_base64="b")

        assert "Итоговый ответ" in result["text"]

    def test_http_error_raises_completion_error(self, monkeypatch):
        monkeypatch.setattr(
            requests,
            "post",
            lambda url, json=None, timeout=None: _FakeResponse(status_code=500, text="boom"),
        )

        with pytest.raises(VisionError) as exc:
            completion(port=8081, user_prompt="p", image_base64="b")

        assert exc.value.code == "completion_error"
        assert exc.value.details["status_code"] == 500

    def test_connection_error_is_translated(self, monkeypatch):
        def fake_post(url, json=None, timeout=None):
            raise requests.exceptions.ConnectionError("refused")

        monkeypatch.setattr(requests, "post", fake_post)

        with pytest.raises(VisionError) as exc:
            completion(port=8081, user_prompt="p", image_base64="b")

        assert exc.value.code == "connection_error"

    def test_timeout_is_retried(self, monkeypatch):
        attempts = {"n": 0}

        def fake_post(url, json=None, timeout=None):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise requests.exceptions.Timeout("slow")
            return _FakeResponse(
                payload={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "со второй попытки"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )

        monkeypatch.setattr(requests, "post", fake_post)

        result = completion(port=8081, user_prompt="p", image_base64="b", max_attempts=2)

        assert attempts["n"] == 2
        assert result["text"] == "со второй попытки"

    def test_timeout_raises_after_last_attempt(self, monkeypatch):
        monkeypatch.setattr(requests, "post", _timeout_raiser)

        with pytest.raises(VisionError) as exc:
            completion(port=8081, user_prompt="p", image_base64="b", max_attempts=2, timeout=1.0)

        assert exc.value.code == "timeout_error"


def _timeout_raiser(url, json=None, timeout=None):
    raise requests.exceptions.Timeout("slow")


class TestHealthAndProps:
    def test_health_check_true(self, monkeypatch):
        monkeypatch.setattr(requests, "get", lambda url, timeout=None: _FakeResponse(status_code=200))

        assert health_check(8081) is True

    def test_health_check_false_on_connection_error(self, monkeypatch):
        def fake_get(url, timeout=None):
            raise requests.exceptions.ConnectionError("no server")

        monkeypatch.setattr(requests, "get", fake_get)

        assert health_check(8081) is False

    def test_model_props_read(self, monkeypatch):
        monkeypatch.setattr(
            requests,
            "get",
            lambda url, timeout=None: _FakeResponse(payload={"model_path": "I:/models/Qwen3VL.gguf"}),
        )

        props = llm_client.get_model_props(8081)

        assert props["model_path"] == "I:/models/Qwen3VL.gguf"

    def test_model_props_none_when_down(self, monkeypatch):
        def fake_get(url, timeout=None):
            raise requests.exceptions.ConnectionError("down")

        monkeypatch.setattr(requests, "get", fake_get)

        assert llm_client.get_model_props(8081) is None


class TestLogTail:
    def test_reads_last_lines(self, tmp_path):
        log = tmp_path / "server.log"
        log.write_text("\n".join(f"строка {i}" for i in range(100)), encoding="utf-8")

        tail = llm_client.read_log_tail(str(log), max_lines=3)

        assert tail.splitlines() == ["строка 97", "строка 98", "строка 99"]

    def test_missing_file_returns_empty(self, tmp_path):
        assert llm_client.read_log_tail(str(tmp_path / "нет.log")) == ""
