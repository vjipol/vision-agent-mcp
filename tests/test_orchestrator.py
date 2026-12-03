"""Тесты пайплайна orchestrator: кэш, парсинг ответа, ретраи, метрики."""

import json
import time

import pytest

from vision_agent import orchestrator
from vision_agent.errors import EmptyResponseError
from vision_agent.orchestrator import (
    extract_json_object,
    is_degenerate,
    measure_repetition,
    process_image,
)


def make_response(text, prompt_tokens=800, completion_tokens=120, timings=True, stop_type="stop"):
    return {
        "text": text,
        "raw_content": text,
        "stop_type": stop_type,
        "stopped_limit": stop_type == "limit",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_time_sec": 1.5,
        "prompt_tps": 42.0 if timings else 0.0,
        "gen_tps": 22.5 if timings else 0.0,
    }


@pytest.fixture
def mock_model(monkeypatch):
    """Подменяет сетевой слой: сервер считаем поднятым, ответы задаёт тест."""
    monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return make_response("ответ")

    monkeypatch.setattr(orchestrator, "completion", fake_completion)
    return calls


def set_response(monkeypatch, responses):
    """responses — список ответов (или callable) для последовательных вызовов."""
    calls = []
    queue = list(responses)

    def fake_completion(**kwargs):
        calls.append(kwargs)
        item = queue.pop(0) if queue else make_response("запасной ответ достаточной длины")
        if callable(item):
            return item(**kwargs)
        return item

    monkeypatch.setattr(orchestrator, "completion", fake_completion)
    return calls


class TestJsonExtraction:
    def test_plain_json_object(self):
        assert extract_json_object('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        text = 'Вот результат:\n```json\n{"analysis": "схема", "key_elements": ["A"]}\n```\nГотово.'

        parsed = extract_json_object(text)

        assert parsed["analysis"] == "схема"
        assert parsed["key_elements"] == ["A"]

    def test_fence_without_language(self):
        assert extract_json_object('```\n{"tags": ["a"]}\n```') == {"tags": ["a"]}

    def test_json_with_surrounding_text(self):
        assert extract_json_object('До: {"x": 2} После') == {"x": 2}

    def test_invalid_json_returns_none(self):
        assert extract_json_object("совсем не json") is None

    def test_empty_text(self):
        assert extract_json_object("") is None


class TestDegenerationMetric:
    """Метрика не должна ругаться на нормальный текст, но ловить зацикливание."""

    NORMAL = (
        "На изображении изображена архитектурная схема сервиса. Слева расположен внешний "
        "шлюз, который принимает запросы клиентов и передаёт их внутренним сервисам. "
        "Центральная часть отвечает за аутентификацию и проверку прав доступа. Справа "
        "находится база данных, куда записываются результаты обработки запросов."
    )
    LOOP = " ".join(["повтор повтор повтор повтор"] * 15)

    def test_normal_text_is_not_degenerate(self):
        degenerate, ratio = is_degenerate(self.NORMAL, threshold=0.05)

        assert degenerate is False
        assert ratio <= 0.05

    def test_looped_text_is_degenerate(self):
        degenerate, ratio = is_degenerate(self.LOOP, threshold=0.05)

        assert degenerate is True
        assert ratio > 0.5

    def test_short_answer_is_skipped(self):
        """Короткий ответ не проверяем: на малой выборке доля повтора неустойчива."""
        assert is_degenerate("да нет наверное", threshold=0.05) == (False, 0.0)

    def test_single_repeat_pair_is_not_degenerate(self):
        """Два случайно совпавших n-грамма — не зацикливание."""
        text = self.NORMAL + " Ключевая деталь здесь. Ключевая деталь здесь и там."

        assert is_degenerate(text, threshold=0.05)[0] is False

    def test_measure_repetition_counts_ngrams(self):
        ratio, repeats = measure_repetition(self.LOOP, ngram_size=4)

        assert repeats == 57  # 60 слов -> 57 четырёхграмм, все одинаковые
        assert ratio == 1.0

    def test_empty_and_short_text(self):
        assert measure_repetition("") == (0.0, 0)
        assert measure_repetition("два слова") == (0.0, 0)


class TestAnalyzeImage:
    def test_parses_structured_output(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        answer = json.dumps(
            {
                "analysis": "Архитектурная схема микросервисов",
                "key_elements": ["API Gateway", "Auth Service"],
                "confidence": "high",
            }
        )
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response(f"```json\n{answer}\n```"))

        result = process_image(sample_image, "analyze_image")

        assert result["analysis"] == "Архитектурная схема микросервисов"
        assert result["key_elements"] == ["API Gateway", "Auth Service"]
        assert result["confidence"] == "high"
        assert result["model"] == "Qwen3VL-4B-Thinking-Q4_K_M"
        assert result["context"] == 8192
        assert result["prompt_tps"] == 42.0
        assert result["gen_tps"] == 22.5
        assert result["total_prompt_tokens"] == 800
        assert result["total_completion_tokens"] == 120
        assert result["cache_hit"] is False
        assert result["final_fallback"] is False

    def test_falls_back_to_raw_text_without_json(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response("Просто текст описания"))

        result = process_image(sample_image, "analyze_image")

        assert result["analysis"] == "Просто текст описания"
        assert result["key_elements"] == []
        # Ответ короткий, но генерация дошла до конца — уверенность средняя.
        assert result["confidence"] == "medium"

    def test_truncated_answer_lowers_confidence(self, state_dir, sample_image, monkeypatch):
        """Обрыв по лимиту токенов означает, что текст вырезан на полуслове."""
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(
            orchestrator,
            "completion",
            lambda **kw: make_response("Начало длинного описания", stop_type="limit"),
        )

        result = process_image(sample_image, "ocr_image")

        assert result["confidence"] == "low"


class TestOcrImage:
    def test_returns_plain_text(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        invoice = (
            "ИНВОЙС №12345\n"
            "Дата: 01.01.2026\n"
            'Поставщик: ООО "Компания"\n'
            "Сумма: 31000 ₽"
        )
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response(invoice))

        result = process_image(sample_image, "ocr_image")

        assert result["text"] == invoice
        assert result["language_detected"] == "ru"
        assert result["confidence"] == "high"

    def test_detects_english(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(
            orchestrator, "completion", lambda **kw: make_response("INVOICE #12345\nDate: 2026-01-01")
        )

        assert process_image(sample_image, "ocr_image")["language_detected"] == "en"


class TestDescribeAndTable:
    def test_describe_image_tags(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        payload = json.dumps({"description": "Уличная сцена вечером", "tags": ["urban", "evening"]})
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response(f"```json\n{payload}\n```"))

        result = process_image(sample_image, "describe_image")

        assert result["description"] == "Уличная сцена вечером"
        assert result["tags"] == ["urban", "evening"]

    def test_extract_table_rows(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        payload = json.dumps(
            {
                "table": [
                    {"Наименование": "Товар А", "Цена": "1500 ₽"},
                    {"Наименование": "Товар Б", "Цена": "3200 ₽"},
                ]
            }
        )
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response(f"```json\n{payload}\n```"))

        result = process_image(sample_image, "extract_table", description="Наименование, Цена")

        assert result["rows_extracted"] == 2
        assert result["table"][0]["Наименование"] == "Товар А"
        assert result["table"][1]["Цена"] == "3200 ₽"

    def test_description_is_passed_to_prompt(self, state_dir, sample_image, monkeypatch):
        calls = set_response(monkeypatch, [make_response("таблица")])
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        process_image(sample_image, "extract_table", description="Наименование, Цена")

        assert "Наименование, Цена" in calls[0]["user_prompt"]


class TestCaching:
    def test_second_call_hits_cache(self, state_dir, sample_image, mock_model):
        first = process_image(sample_image, "analyze_image")
        second = process_image(sample_image, "analyze_image")

        assert first["cache_hit"] is False
        assert second["cache_hit"] is True
        assert second["content"] == first["content"]
        assert len(mock_model) == 1, "Повторный вызов не должен ходить в модель"

    def test_cache_hit_reports_own_time(self, state_dir, sample_image, monkeypatch):
        """При попадании в кэш wall_time — время обращения, а не время исходного расчёта."""
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        def slow_completion(**kwargs):
            time.sleep(0.25)
            return make_response("Ответ модели достаточной длины для проверки")

        monkeypatch.setattr(orchestrator, "completion", slow_completion)

        first = process_image(sample_image, "analyze_image")
        second = process_image(sample_image, "analyze_image")

        assert first["wall_time_sec"] >= 0.25
        assert second["wall_time_sec"] < first["wall_time_sec"] / 10

    def test_cache_is_per_tool(self, state_dir, sample_image, mock_model):
        """Кэш различает инструменты: два вызова — по одному на каждый."""
        process_image(sample_image, "analyze_image")
        process_image(sample_image, "describe_image")

        assert len(mock_model) == 2

    def test_cache_invalidated_when_file_changes(self, state_dir, sample_image, mock_model):
        from PIL import Image

        process_image(sample_image, "analyze_image")
        Image.new("RGB", (64, 48), (0, 0, 255)).save(sample_image)
        process_image(sample_image, "analyze_image")

        assert len(mock_model) == 2, "Изменился файл — кэш должен быть невалиден"

    def test_cache_survives_invalidation_by_model_params(self, state_dir, sample_image, monkeypatch, mock_model):
        from vision_agent.config import get_config

        process_image(sample_image, "analyze_image")

        # Меняем параметры генерации — ключ кэша обязан измениться.
        get_config()["model_name"] = "Другая-модель"
        process_image(sample_image, "analyze_image")

        assert len(mock_model) == 2


class TestRetries:
    # Зацикливание: один и тот же n-грамм повторяется много раз подряд.
    DEGENERATE = " ".join(["тест тест тест тест"] * 12)

    def test_degeneration_triggers_retry_with_escalation(self, state_dir, sample_image, monkeypatch):
        calls = set_response(
            monkeypatch,
            [make_response(self.DEGENERATE, completion_tokens=200), make_response("Нормальный ответ модели")],
        )
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        result = process_image(sample_image, "analyze_image")

        assert result["degenerate_retries"] == 1
        assert len(calls) == 2
        assert calls[0]["temperature"] < calls[1]["temperature"]
        assert calls[0]["repeat_penalty"] < calls[1]["repeat_penalty"]

    def test_final_fallback_uses_simplified_prompt(self, state_dir, sample_image, monkeypatch):
        """После всех ретраев включается упрощённый промпт без JSON-требований."""
        calls = set_response(
            monkeypatch,
            [make_response(self.DEGENERATE, completion_tokens=200) for _ in range(3)],
        )
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        result = process_image(sample_image, "analyze_image")

        assert len(calls) == 3
        assert "Без JSON" in calls[2]["user_prompt"]
        assert result["final_fallback"] is True
        assert result["final_fallback_reason"] == "degeneration_detected"

    def test_empty_response_raises_after_retries(self, state_dir, sample_image, monkeypatch):
        set_response(
            monkeypatch,
            [make_response("", prompt_tokens=1000, completion_tokens=0) for _ in range(3)],
        )
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        with pytest.raises(EmptyResponseError) as exc:
            process_image(sample_image, "analyze_image")

        assert exc.value.code == "empty_response"

    def test_short_answer_allowed_on_small_context(self, state_dir, sample_image, monkeypatch):
        """Короткий ответ при маленьком входном контексте — не повод для ретрая."""
        calls = set_response(monkeypatch, [make_response("Коротко.", prompt_tokens=10, completion_tokens=2)])
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        result = process_image(sample_image, "analyze_image")

        assert len(calls) == 1
        assert result["content"] == "Коротко."


class TestMetricsAndWarnings:
    def test_resize_warning_in_metadata(self, state_dir, large_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response("Описание картинки"))

        result = process_image(large_image, "describe_image")

        assert any("2000x1500" in w for w in result["warnings"])

    def test_no_warning_for_small_image(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response("Описание"))

        assert "warnings" not in process_image(sample_image, "describe_image")

    def test_tokens_accumulate_across_retries(self, state_dir, sample_image, monkeypatch):
        set_response(
            monkeypatch,
            [
                make_response(TestRetries.DEGENERATE, completion_tokens=200),
                make_response("Нормальный ответ модели достаточной длины"),
            ],
        )
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        result = process_image(sample_image, "analyze_image")

        assert result["total_prompt_tokens"] == 1600
        assert result["total_completion_tokens"] == 320

    def test_run_logged(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: make_response("Описание"))

        process_image(sample_image, "describe_image")

        runs = (state_dir / "runs.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(runs) == 1
        assert json.loads(runs[0])["tool"] == "describe_image"

    def test_failed_run_logged(self, state_dir, sample_image, monkeypatch):
        set_response(monkeypatch, [make_response("", prompt_tokens=1000, completion_tokens=0) for _ in range(3)])
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})

        with pytest.raises(EmptyResponseError):
            process_image(sample_image, "analyze_image")

        runs = (state_dir / "runs.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert json.loads(runs[0])["error"] == "empty_response"
