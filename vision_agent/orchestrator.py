"""Пайплайн: чтение изображения → ресайз → base64 → промпт → Qwen3VL → структурированный ответ."""

import json
import re
import time
from collections import Counter
from typing import Any

from .config import get_config, get_generation_params
from .errors import (
    DegenerationDetectedError,
    EmptyResponseError,
    ImageReadError,
    VisionError,
)
from .llm_client import completion, prepare_image
from .model_server import ensure_server
from .prompts import (
    build_fallback_prompt,
    build_prompts,
    supports_json_output,
)
from .state import cache_get, cache_set, file_content_hash, log_run

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")


def measure_repetition(text: str, ngram_size: int = 4) -> tuple[float, int]:
    """Доля самого частого n-грамма слов и число его повторов.

    Считаем именно n-граммы, а не биграммы: в коротком связном тексте биграммы
    повторяются естественно («и в», «что это»), и порог 0.05 срабатывал бы на
    нормальном ответе. Пара (доля, число повторов) нужна обе: доля без числа
    повторов ловит случайные совпадения, а не зацикливание модели.
    """
    if not text:
        return 0.0, 0

    words = text.split()
    if len(words) < ngram_size:
        return 0.0, 0

    ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
    if not ngrams:
        return 0.0, 0

    most_common_count = Counter(ngrams).most_common(1)[0][1]
    return most_common_count / len(ngrams), most_common_count


def is_degenerate(
    text: str,
    threshold: float,
    ngram_size: int = 4,
    min_repeat_count: int = 3,
    min_words: int = 24,
) -> tuple[bool, float]:
    """Признак вырождения и измеренная доля повтора.

    Короткие ответы не проверяем вовсе: на малом числе n-грамм доля повтора
    статистически неустойчива, и ретрай только зря потратит время.
    """
    words = text.split()
    if len(words) < min_words:
        return False, 0.0

    ratio, repeats = measure_repetition(text, ngram_size)
    degenerate = ratio > threshold and repeats >= min_repeat_count
    if degenerate and looks_structured(text) and ratio < 0.5:
        # Бланк с повторяющимися подписями полей — не вырождение: повторы
        # должны захватить ответ целиком, чтобы это стало зацикливанием.
        degenerate = False
    return degenerate, ratio


def dedupe_repeated_lines(text: str) -> tuple[str, int]:
    """Убрать повторяющиеся строки (шум OCR и стыков плиток).

    Дубликат — та же строка с точностью до пробелов и регистра, достаточно
    длинная, чтобы повтор считать шумом: короткие подписи бланка («Итого:»)
    законно повторяются и не дедуплицируются. Возвращает (текст, сколько убрано).
    """
    if not text:
        return "", 0

    result: list[str] = []
    seen: set[str] = set()
    removed = 0
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) >= 10:
            key = re.sub(r"\s+", " ", stripped).lower()
            if key in seen:
                removed += 1
                continue
            seen.add(key)
        result.append(line)
    return "\n".join(result), removed


def extract_json_object(text: str) -> dict | None:
    """Достать JSON-объект из ответа модели.

    Модель может обрамить его блоком ```json, добавить текст до/после или
    вставить одинарные кавычки — пробуем всё по порядку.
    """
    if not text:
        return None

    candidates: list[str] = []

    for match in _FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        if not candidate:
            continue
        for parsed in (candidate, candidate.replace("'", '"')):
            try:
                result = json.loads(parsed)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(result, dict):
                return result
    return None


def _detect_language(text: str) -> str:
    """Грубое определение языка по алфавиту (достаточно для metadata)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unknown"

    cyrillic = sum(1 for c in letters if _CYRILLIC_RE.match(c))
    latin = sum(1 for c in letters if c.isascii() and c.isalpha())
    total = cyrillic + latin
    if total == 0:
        return "unknown"
    if cyrillic / total > 0.5:
        return "ru"
    if latin / total > 0.5:
        return "en"
    return "mixed"


# Граница «осмысленного» ответа: короче — модель, скорее всего, не нашла текста
# или едва начала описывать картинку.
_CONFIDENCE_MEANINGFUL_CHARS = 30


def _confidence_from_response(text: str, truncated: bool, retried: bool) -> tuple[str, str]:
    """Оценка уверенности, когда модель не вернула свою.

    Длина сама по себе — плохой сигнал (короткий корректный OCR бывает у
    пустых форм), поэтому главные признаки другие: обрыв по лимиту токенов
    (текст вырезан на полуслове — доверять нельзя) и повторный проход.
    Возвращает (уровень, источник) — источник попадает в ответ агента.
    """
    if truncated:
        return "low", "truncated"
    if not text.strip():
        return "low", "empty"
    if retried:
        return "medium", "retried"
    if len(text) > _CONFIDENCE_MEANINGFUL_CHARS:
        return "high", "meaningful"
    return "medium", "short"


def _as_string_list(value: Any) -> list[str]:
    """Привести значение к списку строк, отбросив мусор."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [f"{k}: {v}" for k, v in value.items()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value)]


def _as_table(value: Any) -> list[dict]:
    """Привести значение к списку словарей-строк таблицы."""
    if not isinstance(value, list):
        return []

    rows: list[dict] = []
    for row in value:
        if isinstance(row, dict):
            rows.append({str(k): v for k, v in row.items()})
        elif isinstance(row, list) and row:
            # Плоский список ячеек — превращаем в колонки по индексам.
            rows.append({str(i): cell for i, cell in enumerate(row)})
    return rows


def looks_structured(text: str) -> bool:
    """Похоже на бланк/форму: много коротких строк с подписью поля.

    Бланки (анкеты, накладные) — легитимные короткие ответы: строка-подпись
    плюс линия заполнения повторяются, но вырождением не являются.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 6:
        return False

    # Порог «короткой строки» покрывает строки бланка вида
    # «ФИО: ______________________» (27 символов): подпись поля плюс линия
    # для заполнения — это законная структура, а не вырождение.
    short_lines = sum(1 for line in lines if len(line.strip()) <= 32)
    return short_lines / len(lines) >= 0.5


def _as_bbox(value: Any) -> list[float] | None:
    """Привести bbox к [x1, y1, x2, y2] в долях 0..1 (None, если это мусор).

    Числа > 1 у всех четырёх координат трактуются как проценты. Перекошенные
    углы переупорядочиваются; неполный список, строка, None и значения вне
    диапазона — мусор без спасения.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        nums = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if all(n > 1 for n in nums):
        nums = [n / 100 for n in nums]
    if any(n < 0 or n > 1 for n in nums):
        return None
    x1, y1, x2, y2 = nums
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _as_matches(value: Any) -> list[dict]:
    """Привести значение к списку словарей-совпадений."""
    if not isinstance(value, list):
        return []

    matches: list[dict] = []
    for item in value:
        if isinstance(item, dict):
            entry = {
                "text": str(item.get("text", "")).strip(),
                "location": str(item.get("location", "")).strip(),
                "details": str(item.get("details", "")).strip(),
            }
            bbox = _as_bbox(item.get("bbox"))
            if bbox is not None:
                entry["bbox"] = bbox
            if any(entry.values()):
                matches.append(entry)
        elif isinstance(item, str) and item.strip():
            matches.append({"text": item.strip(), "location": "", "details": ""})
    return matches


def build_result(
    tool_name: str,
    image_path: str,
    text: str,
    metrics: dict,
    parsed: dict | None = None,
) -> dict:
    """Собрать структурированный ответ инструмента."""
    cfg = get_config()
    parsed = parsed or {}

    result: dict[str, Any] = {
        "image_path": image_path,
        # Какой инструмент дал этот результат: в кэше лежат записи разных
        # инструментов, и без метки их невозможно различить при отладке.
        "tool": tool_name,
        "model": cfg.get("model_name"),
        "context": cfg["server_launch"].get("ctx", 8192),
        "content": text,
        "wall_time_sec": metrics.get("wall_time_sec", 0.0),
        "prompt_tps": metrics.get("prompt_tps", 0.0),
        "gen_tps": metrics.get("gen_tps", 0.0),
        "total_prompt_tokens": metrics.get("prompt_tokens", 0),
        "total_completion_tokens": metrics.get("completion_tokens", 0),
        "degenerate_retries": metrics.get("degenerate_retries", 0),
        "cache_hit": False,
        "final_fallback": bool(metrics.get("final_fallback", False)),
        "final_fallback_reason": metrics.get("final_fallback_reason"),
    }

    # Адаптивное разрешение: показываем выбор "auto", чтобы агент мог понять,
    # на каком потолке читался документ (1024 у фото, 1536 у текста).
    if metrics.get("resolution_mode"):
        result["resolution_mode"] = metrics["resolution_mode"]
        result["detail_density"] = metrics.get("detail_density")
        result["chosen_dimension"] = metrics.get("chosen_dimension")

    if metrics.get("warnings"):
        result["warnings"] = metrics["warnings"]

    truncated = bool(metrics.get("truncated", False))
    retried = bool(metrics.get("degenerate_retries", 0))

    if tool_name == "analyze_image":
        result["analysis"] = parsed.get("analysis") or text
        result["key_elements"] = _as_string_list(parsed.get("key_elements"))
        level, source = _confidence_from_response(result["analysis"], truncated, retried)
        result["confidence"] = parsed.get("confidence") or level
        result["confidence_source"] = "model" if parsed.get("confidence") else source

    elif tool_name == "ocr_image":
        result["text"] = parsed.get("text") or text
        result["language_detected"] = parsed.get("language_detected") or _detect_language(result["text"])
        level, source = _confidence_from_response(result["text"], truncated, retried)
        result["confidence"] = parsed.get("confidence") or level
        result["confidence_source"] = "model" if parsed.get("confidence") else source

    elif tool_name == "describe_image":
        result["description"] = parsed.get("description") or text
        result["tags"] = _as_string_list(parsed.get("tags"))
        level, source = _confidence_from_response(result["description"], truncated, retried)
        result["confidence"] = parsed.get("confidence") or level
        result["confidence_source"] = "model" if parsed.get("confidence") else source

    elif tool_name == "extract_table":
        table = _as_table(parsed.get("table"))
        result["table"] = table
        result["rows_extracted"] = parsed.get("rows_extracted") or len(table)

    elif tool_name == "find_in_image":
        matches = _as_matches(parsed.get("matches"))
        # found обязан соответствовать фактическому числу совпадений: модель
        # иногда пишет found: true, не вернув ни одного matches.
        found = parsed.get("found")
        if isinstance(found, str):
            found = found.strip().lower() in ("true", "да", "yes", "1")
        result["found"] = bool(matches) if found is None else bool(found and matches)
        result["matches"] = matches

    return result


def _call_model(
    cfg: dict,
    system_prompt: str,
    user_prompt: str,
    image_base64: str,
    temperature: float,
    repeat_penalty: float,
) -> dict:
    """Один вызов модели с параметрами из конфигурации."""
    sl = cfg["server_launch"]
    return completion(
        port=sl["port"],
        host=sl.get("host", "127.0.0.1"),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_base64=image_base64,
        temperature=temperature,
        top_p=get_generation_params(cfg)["top_p"],
        repeat_penalty=repeat_penalty,
        n_predict=cfg.get("n_predict", 4096),
        timeout=cfg.get("request_timeout_sec", 300),
    )


def _validate_response(text: str, response: dict, cfg: dict) -> None:
    """Проверить ответ на пустоту и вырождение."""
    if not text or not text.strip():
        raise EmptyResponseError(response.get("completion_tokens", 0))

    # Бланк с короткими строками («ФИО: ____») — законный короткий ответ:
    # не отправляем его в ретрай по порогу длины.
    if looks_structured(text):
        return

    threshold = cfg.get("degeneration_threshold", 0.05)
    degenerate, ratio = is_degenerate(
        text,
        threshold,
        ngram_size=cfg.get("degeneration_ngram_size", 4),
        min_repeat_count=cfg.get("degeneration_min_repeat_count", 3),
        min_words=cfg.get("degeneration_min_words", 24),
    )
    if degenerate:
        raise DegenerationDetectedError(ratio)

    min_tokens = cfg.get("min_response_tokens", 20)
    prompt_tokens = response.get("prompt_tokens", 0)
    short_answer_floor = cfg.get("short_answer_min_prompt_tokens", 100)
    completion_tokens = response.get("completion_tokens", 0)

    # Короткий ответ подозрителен только если контекст был большим:
    # на маленьком изображении и коротком промпте это нормально.
    if prompt_tokens >= short_answer_floor and completion_tokens < min_tokens:
        raise EmptyResponseError(completion_tokens)


def process_image(image_path: str, tool_name: str, description: str = "") -> dict:
    """Обработать изображение выбранным инструментом.

    Args:
        image_path: путь к изображению на диске
        tool_name: analyze_image | ocr_image | describe_image | extract_table | find_in_image
        description: уточнение полей для extract_table

    Returns:
        Структурированный результат с метаданными генерации.
    """
    cfg = get_config()
    started = time.time()

    # 1. Модель должна быть поднята (или уже работает).
    ensure_server(cfg)

    # 2. Кэш по пути + хешу содержимого + инструменту + модели.
    try:
        content_hash = file_content_hash(image_path)
    except OSError as exc:
        raise ImageReadError(image_path, type(exc).__name__) from exc

    cached = cache_get(image_path, content_hash, tool_name)
    if cached is not None:
        cached = {**cached, "cache_hit": True, "wall_time_sec": round(time.time() - started, 3)}
        log_run(
            {
                "tool": tool_name,
                "image_path": image_path,
                "cache_hit": True,
                "wall_time_sec": cached["wall_time_sec"],
            }
        )
        return cached

    # 3. Изображение → JPEG base64 (ресайз, при необходимости — плитки).
    image_chunks, image_meta = prepare_image(image_path, tool_name)
    was_resized = image_meta.get("resized", False)
    chunk_count = image_meta.get("chunks", 1)

    metrics: dict[str, Any] = {
        "wall_time_sec": 0.0,
        "prompt_tps": 0.0,
        "gen_tps": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "degenerate_retries": 0,
        "image_chunks": chunk_count,
    }
    warnings: list[str] = []
    if was_resized:
        original = image_meta.get("original_size", ["?", "?"])
        warnings.append(
            f"Изображение уменьшено до {cfg.get('max_dimension', 1024)}px "
            f"для экономии VRAM (было {original[0]}x{original[1]})"
        )
    if chunk_count > 1:
        cols, rows = image_meta.get("chunk_grid", [0, 0])
        warnings.append(
            f"Изображение разбито на {chunk_count} плитки ({cols}x{rows}) "
            f"и передано одним запросом, чтобы не потерять мелкий текст"
        )

    gen = get_generation_params(cfg)
    max_retries = cfg.get("max_retries", 2)
    retry_temp_delta = cfg.get("retry_temperature_delta", 0.15)
    retry_rp_delta = cfg.get("retry_repeat_penalty_delta", 0.05)

    system_prompt, user_prompt = build_prompts(tool_name, description)
    response_text = ""
    last_error: Exception | None = None
    total_prompt_tokens = 0
    total_completion_tokens = 0

    # 4. Генерация с защитой от вырождения и пустых ответов.
    for attempt in range(max_retries + 1):
        is_fallback = attempt == max_retries
        # Эскалация параметров на каждом ретрае: 0 → базовые, 1 → +delta, 2 → +2*delta.
        temperature = gen["temperature"] + retry_temp_delta * attempt
        repeat_penalty = gen["repeat_penalty"] + retry_rp_delta * attempt
        if is_fallback:
            temperature = gen["temperature"] + 0.2
            repeat_penalty = gen["repeat_penalty"] + 0.1
            user_prompt = build_fallback_prompt(tool_name)

        try:
            response = _call_model(
                cfg, system_prompt, user_prompt, image_chunks, temperature, repeat_penalty
            )
        except VisionError as exc:
            # Сетевые/серверные сбои ретраить смысла нет — пробрасываем.
            last_error = exc


            break

        response_text = response.get("text", "")
        total_prompt_tokens += response.get("prompt_tokens", 0)
        total_completion_tokens += response.get("completion_tokens", 0)
        metrics["prompt_tps"] = response.get("prompt_tps", 0.0)
        metrics["gen_tps"] = response.get("gen_tps", 0.0)
        metrics["prompt_tokens"] = total_prompt_tokens
        metrics["completion_tokens"] = total_completion_tokens
        # finish_reason == "length" означает, что ответ обрезан по max_tokens.
        metrics["truncated"] = bool(response.get("stopped_limit"))

        if is_fallback:
            break

        try:
            _validate_response(response_text, response, cfg)
            last_error = None
            break
        except (DegenerationDetectedError, EmptyResponseError) as exc:
            last_error = exc
            metrics["degenerate_retries"] += 1
            if isinstance(exc, DegenerationDetectedError):
                metrics["last_repetition_ratio"] = exc.details.get("repetition_ratio")
            continue

    # 5. Упрощённый промпт тоже не помог — отдаём ошибку, а не мусор.
    if last_error is not None and not response_text.strip():
        log_run(
            {
                "tool": tool_name,
                "image_path": image_path,
                "error": last_error.code,
                "message": last_error.message,
                "wall_time_sec": round(time.time() - started, 3),
            }
        )
        raise last_error

    metrics["wall_time_sec"] = round(time.time() - started, 3)
    metrics["warnings"] = warnings
    if last_error is not None:
        metrics["final_fallback"] = True
        metrics["final_fallback_reason"] = getattr(last_error, "code", "unknown")
    # Адаптивное разрешение: агент видит, какой потолок выбрал "auto" и почему.
    if image_meta.get("resolution_mode"):
        metrics["resolution_mode"] = image_meta["resolution_mode"]
        metrics["detail_density"] = image_meta.get("detail_density")
        metrics["chosen_dimension"] = image_meta.get("chosen_dimension")


    parsed = extract_json_object(response_text) if supports_json_output(tool_name) else None
    result = build_result(tool_name, image_path, response_text, metrics, parsed)

    cache_set(image_path, content_hash, tool_name, result)
    log_run(
        {
            "tool": tool_name,
            "image_path": image_path,
            "wall_time_sec": metrics["wall_time_sec"],
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "prompt_tps": metrics["prompt_tps"],
            "gen_tps": metrics["gen_tps"],
            "degenerate_retries": metrics["degenerate_retries"],
            "final_fallback": metrics.get("final_fallback", False),
            "resized": was_resized,
            "cache_hit": False,
        }
    )
    return result