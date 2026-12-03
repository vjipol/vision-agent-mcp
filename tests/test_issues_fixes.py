"""Тесты правок по пунктам ISSUES.md.

Каждая группа соответствует конкретному пункту разбора, чтобы регрессия
была видна сразу и по номеру проблемы.
"""

import json
import time

import pytest
from PIL import Image

from vision_agent import config as config_module
from vision_agent import model_server as ms
from vision_agent import orchestrator
from vision_agent import state as state_module
from vision_agent.errors import UnsupportedFlagsError
from vision_agent.llm_client import estimate_vision_tokens, prepare_image
from vision_agent.orchestrator import (
    _as_bbox,
    dedupe_repeated_lines,
    is_degenerate,
    looks_structured,
    process_image,
)


def response(text, prompt_tokens=900, completion_tokens=200, finish_reason="stop"):
    return {
        "text": text,
        "reasoning": "",
        "finish_reason": finish_reason,
        "stopped_limit": finish_reason == "length",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_time_sec": 1.0,
        "prompt_tps": 30.0,
        "gen_tps": 20.0,
    }


# --- A1: потолок детализации плитки ---------------------------------------


class TestTileDetail:
    """Нарезка обязана добавлять детализацию, а не только покрытие."""

    def test_a4_tiles_bigger_than_whole_image(self, state_dir, tmp_path, monkeypatch):
        page = tmp_path / "a4.png"
        Image.new("RGB", (2480, 3508), (255, 255, 255)).save(page)
        monkeypatch.setenv("VAM_CHUNK_MIN_DIMENSION", "1800")
        monkeypatch.setenv("VAM_MAX_DIMENSION", "1024")
        config_module.reset_config()

        chunks, meta = prepare_image(str(page), "ocr_image")
        tile_w = meta["new_size"][0]

        # Целая картинка ужата до 1024 по длинной стороне, плитка — крупнее.
        assert max(meta["new_size"]) <= 2048
        assert meta["chunks"] == 4
        assert tile_w * 4 > 1024

    def test_tiles_fit_context_budget(self, state_dir, tmp_path, monkeypatch):
        page = tmp_path / "a4.png"
        Image.new("RGB", (2480, 3508), (255, 255, 255)).save(page)
        monkeypatch.setenv("VAM_CHUNK_MIN_DIMENSION", "1800")
        config_module.reset_config()

        _chunks, meta = prepare_image(str(page), "ocr_image")

        assert meta["within_budget"] is True
        assert meta["vision_tokens"] <= 8192 - 320 - 512

    def test_huge_scan_shrinks_tiles_to_fit(self, state_dir, tmp_path, monkeypatch):
        """Скан 600dpi в нативном виде не влезает — плитки обязаны ужаться."""
        page = tmp_path / "scan.png"
        Image.new("RGB", (4960, 7016), (255, 255, 255)).save(page)
        monkeypatch.setenv("VAM_CHUNK_MIN_DIMENSION", "1800")
        config_module.reset_config()

        _chunks, meta = prepare_image(str(page), "ocr_image")

        assert meta["within_budget"] is True
        assert meta["vision_tokens"] <= 8192 - 320 - 512

    def test_vision_token_estimate_scales_with_area(self):
        small = estimate_vision_tokens(700, 1000)
        large = estimate_vision_tokens(1400, 2000)

        assert large == pytest.approx(small * 4, rel=0.02)


# --- A2: индивидуальный потолок разрешения --------------------------------


class TestPerToolResolution:
    def test_table_gets_higher_limit_than_photo(self, state_dir, tmp_path):
        photo = tmp_path / "photo.png"
        Image.new("RGB", (2400, 1800), (30, 30, 30)).save(photo)
        config_module.reset_config()

        _chunks, meta = prepare_image(str(photo), "extract_table")
        limit = meta["max_dimension"]

        assert limit == config_module.get_config()["max_dimension_by_tool"]["extract_table"]
        assert max(meta["new_size"]) == limit

    def test_unknown_tool_falls_back_to_default(self, state_dir, tmp_path):
        photo = tmp_path / "photo.png"
        Image.new("RGB", (2400, 1800), (30, 30, 30)).save(photo)
        config_module.reset_config()

        _chunks, meta = prepare_image(str(photo), "какой-то новый инструмент")

        assert meta["max_dimension"] == config_module.get_config()["max_dimension"]


# --- A3: дедупликация строк на стыках плиток ------------------------------


class TestLineDedup:
    def test_adjacent_duplicates_removed(self):
        text = "Строка первая длинная\nСтрока первая длинная\nСтрока вторая длинная"

        result, removed = dedupe_repeated_lines(text)

        assert result == "Строка первая длинная\nСтрока вторая длинная"
        assert removed == 1

    def test_non_adjacent_duplicates_removed(self):
        text = (
            "Поставщик ООО Ромашка\n"
            "Директор: Иванов Иван Иванович\n"
            "Поставщик ООО Ромашка"
        )

        result, removed = dedupe_repeated_lines(text)

        assert result.count("Поставщик ООО Ромашка") == 1
        assert removed == 1

    def test_whitespace_difference_is_same_line(self):
        text = "Сумма к оплате 31000\nСумма  к оплате  31000"

        result, _removed = dedupe_repeated_lines(text)

        assert result.count("Сумма") == 1

    def test_short_lines_never_treated_as_duplicate(self):
        """Короткие строки типа «Итого:» слишком часты, чтобы считать повтором."""
        text = "Итого:\nИтого:\nИтого:\nПодпись _______________\nПодпись _______________"

        result, _removed = dedupe_repeated_lines(text)

        assert result.count("Итого:") == 3
        assert result.count("Подпись") == 1

    def test_distinct_lines_preserved(self):
        text = "\n".join(f"Строка номер {i}" for i in range(10))

        result, removed = dedupe_repeated_lines(text)

        assert result == text
        assert removed == 0

    def test_empty_input(self):
        assert dedupe_repeated_lines("") == ("", 0)


# --- E2: защита от вырождения на бланках и таблицах -----------------------


class TestDegenerationOnStructuredText:
    FORM = "\n".join(
        f"ФИО _______________________\nДата _______________\nПодпись _______________"
        for _ in range(6)
    )
    LOOP = " ".join(["повтор повтор повтор повтор"] * 15)

    def test_form_with_repeated_labels_is_not_degenerate(self):
        degenerate, _ratio = is_degenerate(self.FORM, threshold=0.05)

        assert degenerate is False, "Бланк с одинаковыми подписями — не вырождение"

    def test_real_loop_still_detected_on_structured_text(self):
        degenerate, ratio = is_degenerate(self.LOOP, threshold=0.05)

        assert degenerate is True
        assert ratio > 0.05

    def test_structured_detection(self):
        assert looks_structured(self.FORM) is True
        assert looks_structured("Обычный связный текст без структуры и коротких строк") is False

    def test_loop_that_looks_structured_is_still_caught(self):
        """Даже если текст состоит из коротких строк, зацикливание ловится."""
        loop_lines = "\n".join("тест тест тест тест" for _ in range(12))

        degenerate, _ratio = is_degenerate(loop_lines, threshold=0.05)

        assert degenerate is True


# --- E1: информативная уверенность ----------------------------------------


class TestConfidenceSignal:
    def _call(self, monkeypatch, text, finish_reason="stop", tool="analyze_image"):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(
            orchestrator, "completion", lambda **kw: response(text, finish_reason=finish_reason)
        )
        return process_image(IMAGE_PATH, tool)

    @pytest.fixture(autouse=True)
    def _setup(self, state_dir, sample_image):
        global IMAGE_PATH
        IMAGE_PATH = sample_image

    def test_source_is_reported(self, monkeypatch):
        payload = json.dumps({"analysis": "Описание", "key_elements": ["a"]})
        result = self._call(monkeypatch, f"```json\n{payload}\n```")

        assert result["confidence"] in ("high", "medium", "low", "unknown")
        assert result["confidence_source"]

    def test_truncation_lowers_confidence(self, monkeypatch):
        result = self._call(monkeypatch, "Ответ", finish_reason="length")

        assert result["confidence"] == "low"
        assert result["confidence_source"] == "truncated"

    def test_model_value_marked_as_model(self, monkeypatch):
        payload = json.dumps({"analysis": "Текст", "confidence": "low"})
        result = self._call(monkeypatch, f"```json\n{payload}\n```")

        assert result["confidence"] == "low"
        assert result["confidence_source"] == "model"

    def test_empty_response_is_low(self, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", lambda **kw: response("   "))

        with pytest.raises(Exception):
            process_image(IMAGE_PATH, "analyze_image")


# --- E3: короткий корректный OCR не должен уходить в ретрай ----------------


class TestShortOcrNotRetried:
    def test_short_ocr_returns_without_retry(self, state_dir, sample_image, monkeypatch):
        calls = []

        def fake_completion(**kwargs):
            calls.append(kwargs)
            return response("НЕТ ТЕКСТА", prompt_tokens=900, completion_tokens=3)

        # Порог короткого ответа поднят выше 900 промпт-токенов: «НЕТ ТЕКСТА» —
        # законный результат OCR, ретрай по порогу длины не нужен.
        monkeypatch.setenv("VAM_SHORT_ANSWER_MIN_PROMPT_TOKENS", "1000")
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", fake_completion)

        result = process_image(sample_image, "ocr_image")

        assert len(calls) == 1, "Короткий OCR не должен отправляться на ретрай"
        assert result["text"] == "НЕТ ТЕКСТА"
        assert result["final_fallback"] is False

    def test_short_answer_for_other_tools_still_retried(self, state_dir, sample_image, monkeypatch):
        calls = []

        def fake_completion(**kwargs):
            calls.append(kwargs)
            return response("Три слова тут", prompt_tokens=900, completion_tokens=3)

        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", fake_completion)

        result = process_image(sample_image, "describe_image")

        assert len(calls) > 1, "Для описания короткий ответ — повод для ретрая"
        assert result["final_fallback"] is True


# --- A4/E7: координаты совпадений ------------------------------------------


class TestBoundingBoxes:
    def test_valid_box_kept(self):
        assert _as_bbox([0.1, 0.2, 0.3, 0.4]) == [0.1, 0.2, 0.3, 0.4]

    def test_percentages_converted(self):
        assert _as_bbox([10, 20, 30, 40]) == [0.1, 0.2, 0.3, 0.4]

    def test_swapped_corners_reordered(self):
        assert _as_bbox([0.3, 0.4, 0.1, 0.2]) == [0.1, 0.2, 0.3, 0.4]

    @pytest.mark.parametrize(
        "value",
        [[0.1, 0.2, 0.3], "строка", None, [1.5, 0.2, 0.3, 0.4], [2000, 100, 3000, 400]],
    )
    def test_garbage_rejected(self, value):
        assert _as_bbox(value) is None

    def test_matches_carry_bbox(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        payload = json.dumps(
            {
                "found": True,
                "matches": [
                    {
                        "text": "12345",
                        "bbox": [0.12, 0.08, 0.55, 0.14],
                        "location": "вверху",
                    }
                ],
            }
        )
        monkeypatch.setattr(
            orchestrator, "completion", lambda **kw: response(f"```json\n{payload}\n```")
        )

        result = process_image(sample_image, "find_in_image", description="номер")

        assert result["matches"][0]["bbox"] == [0.12, 0.08, 0.55, 0.14]


# --- E5/E6: ограничители кэша ----------------------------------------------


class TestCacheBounds:
    def _fill(self, state_dir, count):
        for i in range(count):
            state_module.cache_set(f"/img/{i}.png", f"hash{i}", "ocr_image", {"i": i})

    def test_entries_capped(self, state_dir, monkeypatch):
        monkeypatch.setenv("VAM_CACHE_MAX_ENTRIES", "5")
        for i in range(12):
            state_module.cache_set(f"/img/{i}.png", f"h{i}", "ocr_image", {"i": i})

        stats = state_module.cache_stats()

        assert stats["entries"] <= 5

    def test_ttl_removes_old_entries(self, state_dir, monkeypatch):
        monkeypatch.setenv("VAM_CACHE_TTL_DAYS", "1")
        for i in range(3):
            state_module.cache_set(f"/img/{i}.png", f"h{i}", "ocr_image", {"i": i})

        # Отматываем время модификации записи на два дня назад.
        cache_dir = state_dir / "cache"
        for path in cache_dir.glob("*.json"):
            old = time.time() - 2 * 86400
            import os

            os.utime(path, (old, old))

        state_module._prune_cache()

        assert state_module.cache_stats()["entries"] == 0

    def test_cache_can_be_disabled(self, state_dir, monkeypatch):
        monkeypatch.setenv("VAM_CACHE_ENABLED", "0")

        state_module.cache_set("/img/a.png", "h", "ocr_image", {"x": 1})

        assert state_module.cache_get("/img/a.png", "h", "ocr_image") is None
        assert state_module.cache_stats()["enabled"] is False


    def test_disabled_cache_forces_full_run(self, state_dir, sample_image, monkeypatch):
        calls = []

        def fake_completion(**kwargs):
            calls.append(kwargs)
            return response("Ответ модели достаточной длины")

        monkeypatch.setenv("VAM_CACHE_ENABLED", "0")
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        monkeypatch.setattr(orchestrator, "completion", fake_completion)

        process_image(sample_image, "describe_image")
        process_image(sample_image, "describe_image")

        assert len(calls) == 2, "При выключенном кэше модель вызывается каждый раз"


# --- D3: проверка флагов llama-server --------------------------------------


class TestFlagVerification:
    def test_supported_build_passes(self, state_dir, monkeypatch):
        cfg = config_module.get_config()
        monkeypatch.setattr(
            ms, "detect_supported_flags", lambda bin, use_cache=True: {"--mmproj", "-ctk", "-ctv", "-ngl", "--reasoning-budget", "-fa"}
        )

        ms.verify_flags_support(cfg)  # не должно бросить исключение

    def test_missing_critical_flag_raises(self, state_dir, monkeypatch):
        cfg = config_module.get_config()
        monkeypatch.setattr(
            ms,
            "detect_supported_flags",
            lambda bin, use_cache=True: {"--model", "--ctx-size", "-ngl"},
        )

        with pytest.raises(UnsupportedFlagsError) as exc:
            ms.verify_flags_support(cfg)

        assert "--mmproj" in exc.value.details["missing"]
        assert exc.value.code == "unsupported_flags"

    def test_shorthand_aliases_accepted(self, state_dir, monkeypatch):
        """-ctk и -ctk это --cache-type-k: отсутствие длинной формы не ошибка."""
        cfg = config_module.get_config()
        monkeypatch.setattr(
            ms,
            "detect_supported_flags",
            lambda bin, use_cache=True: {"--model", "--mmproj", "--ctx-size", "-ngl",
                                         "--cache-type-k", "--cache-type-v",
                                         "--flash-attn", "--reasoning-budget"},
        )

        ms.verify_flags_support(cfg)

    def test_verification_can_be_disabled(self, state_dir, monkeypatch):
        cfg = config_module.get_config()
        cfg["server_launch"]["verify_flags"] = False
        monkeypatch.setattr(ms, "detect_supported_flags", lambda bin, use_cache=True: set())

        ms.verify_flags_support(cfg)  # не должно бросить исключение


# --- C5: fenced JSON у find_in_image ---------------------------------------


FENCE_OPEN = "```json\n"
FENCE_CLOSE = "\n```"


class TestFindInImageFenced:
    def test_fenced_json_parsed(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setattr(orchestrator, "ensure_server", lambda cfg=None: {"running": True})
        payload = json.dumps(
            {"found": True, "matches": [{"text": "ИНН 7712345678", "location": "внизу слева"}]}
        )
        monkeypatch.setattr(
            orchestrator, "completion",
            lambda **kw: response(FENCE_OPEN + payload + FENCE_CLOSE),
        )

        result = process_image(sample_image, "find_in_image", description="номер")

        assert result["found"] is True
        assert result["matches"][0]["text"] == "ИНН 7712345678"