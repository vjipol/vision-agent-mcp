"""HTTP-клиент для llama-server: /health, /props и /completion с base64-изображением."""

import base64
import io
import time
from typing import Any

import requests

from .config import get_config
from .errors import ImageReadError, VisionError
from .preprocess import apply_preprocessing, settings_from_config

# Сколько последних строк лога отдаём в details ошибки запуска
LOG_TAIL_LINES = 40


def _to_jpeg_base64(img, jpeg_quality: int) -> str:
    """Закодировать PIL-изображение в base64 JPEG."""
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=jpeg_quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _open_image(image_path: str):
    """Открыть изображение с приведением к RGB."""
    from PIL import Image

    try:
        img = Image.open(image_path)
        img.load()
    except FileNotFoundError as exc:
        raise ImageReadError(image_path, "file not found") from exc
    except Exception as exc:
        raise ImageReadError(image_path, type(exc).__name__) from exc

    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _downscale(img, max_dimension: int):
    """Уменьшить по большей стороне с сохранением пропорций."""
    from PIL import Image

    max_dim = max(img.size)
    if max_dim <= max_dimension:
        return img, False
    ratio = max_dimension / max_dim
    return (
        img.resize(
            (max(1, int(img.size[0] * ratio)), max(1, int(img.size[1] * ratio))),
            Image.LANCZOS,
        ),
        True,
    )


def encode_image_to_base64(
    image_path: str,
    max_dimension: int = 1024,
    jpeg_quality: int = 85,
) -> tuple[str, dict]:
    """Открыть изображение, при необходимости ужать и закодировать в base64.

    Возвращает (base64_jpeg, metadata) с исходным и итоговым размером.
    """
    img = _open_image(image_path)
    original_size = list(img.size)

    img, resized = _downscale(img, max_dimension)
    encoded = _to_jpeg_base64(img, jpeg_quality)

    metadata = {
        "original_size": original_size,
        "new_size": list(img.size),
        "resized": resized,
        "encoded_bytes": len(encoded),
        "chunks": 1,
    }
    return encoded, metadata


def plan_chunks(width: int, height: int, max_dimension: int, max_grid: int) -> tuple[int, int]:
    """Сколько плиток нужно по каждой оси, чтобы каждая влезла в max_dimension.

    Плитки всегда >= 2 по оси, иначе при сильно вытянутых документах
    получается много тонких полос, которые модель читает хуже, чем одна
    уменьшенная копия.

    Сверху сетка ограничена max_grid. Ограничение принципиально: у Qwen3VL
    плитка 1024px стоит около 900 vision-токенов, поэтому 12 плиток — это
    11 130 токенов, что не влезает в контекст 8192 и приводит к ошибке
    exceed_context_size. Плитки несут смысл только пока суммарно помещаются
    в окно, поэтому делить A4@300dpi на 3x4 бессмысленно — делим на 2x2.
    """
    cols = max(2, -(-width // max_dimension))
    rows = max(2, -(-height // max_dimension))
    return min(cols, max_grid), min(rows, max_grid)


def slice_image(img, cols: int, rows: int, overlap: float = 0.12, max_dimension: int = 0) -> list:
    """Разрезать изображение на сетку плиток с перекрытием.

    Перекрытие обязательно: без него строка текста, попавшая на границу,
    разрезается пополам и теряется в обоих кусках.
    """
    width, height = img.size
    tile_w = width // cols
    tile_h = height // rows
    overlap_x = int(tile_w * overlap)
    overlap_y = int(tile_h * overlap)

    tiles = []
    for row in range(rows):
        for col in range(cols):
            left = max(0, col * tile_w - overlap_x)
            top = max(0, row * tile_h - overlap_y)
            right = min(width, (col + 1) * tile_w + overlap_x)
            bottom = min(height, (row + 1) * tile_h + overlap_y)
            tile = img.crop((left, top, right, bottom))
            if max_dimension:
                tile, _ = _downscale(tile, max_dimension)
            tiles.append(tile)
    return tiles


def _preprocessing_settings(cfg: dict) -> dict | None:
    """Настройки предобработки, если она включена."""
    settings = settings_from_config(cfg)
    if not settings or not settings.get("enabled"):
        return None
    return settings


def _tile_budget(cfg: dict, tool_name: str) -> int:
    """Сколько vision-токенов можно отдать картинкам в одном запросе."""
    ctx = int(cfg["server_launch"].get("ctx", 8192))
    return max(256, ctx - PROMPT_OVERHEAD_TOKENS)


# --- бюджет vision-токенов -------------------------------------------------

# Сколько токенов промпта/системной инструкции вычитаем из контекста,
# прежде чем считать бюджет картинок (320 — промпт, 512 — запас).
PROMPT_OVERHEAD_TOKENS = 832


def estimate_vision_tokens(width: int, height: int) -> int:
    """Оценить vision-токены по размеру: патч 28x28 (2x2 merge от 14x14)."""
    return (width // 28) * (height // 28)


def _fit_tiles(
    img,
    cols: int,
    rows: int,
    overlap: float,
    budget: int,
) -> tuple[list, dict]:
    """Нарезать на плитки и подобрать потолок плитки под бюджет токенов.

    Плитки ужимаются ровно настолько, насколько требует бюджет контекста, и не
    больше: лишнее уменьшение бросает детализацию впустую.
    """
    width, height = img.size
    count = cols * rows

    raw_tiles = slice_image(img, cols, rows, overlap, max_dimension=0)
    needed = estimate_vision_tokens(raw_tiles[0].size[0], raw_tiles[0].size[1]) * count
    planned = needed

    if needed > budget:
        scale = (budget / needed) ** 0.5
        planned = max(256, int(max(raw_tiles[0].size) * scale))
        tiles = slice_image(img, cols, rows, overlap, max_dimension=planned)
    else:
        tiles = raw_tiles

    actual = sum(estimate_vision_tokens(t.size[0], t.size[1]) for t in tiles)
    return tiles, {
        "vision_tokens": actual,
        "vision_tokens_planned": planned,
        "within_budget": actual <= budget,
    }


def _auto_dimension(img, cfg: dict) -> tuple[int, dict]:
    """Выбрать потолок разрешения по плотности деталей на самой картинке.

    Режим "auto" в max_dimension_by_tool: фотография остаётся на дешёвом
    потолке, документ (скриншот, текст) поднимается до плотного. Плотность
    считается на миниатюре, стоимость не зависит от исходного размера.
    Если адаптивный режим выключен, "auto" трактуется консервативно — как
    плотный потолок (лучше потратить время, чем потерять текст).
    """
    from .preprocess import detail_density

    adaptive = cfg.get("adaptive") or {}
    dense = int(adaptive.get("dense_dimension", 1536))
    photo = int(adaptive.get("photo_dimension", 1024))
    threshold = float(adaptive.get("dense_threshold", 0.16))

    if not adaptive.get("enabled", True):
        return dense, {
            "resolution_mode": "auto_off",
            "detail_density": None,
            "chosen_dimension": dense,
        }

    density = detail_density(img)
    chosen = dense if density >= threshold else photo
    return chosen, {
        "resolution_mode": "auto",
        "detail_density": round(density, 4),
        "chosen_dimension": chosen,
    }


def prepare_image(image_path: str, tool_name: str = "") -> tuple[list[str], dict]:
    """Подготовить изображение к отправке.

    Возвращает (список base64 JPEG, metadata). Список содержит одну картинку
    для обычных изображений и несколько — если сработал чанкинг. Все плитки
    уезжают в одном запросе.
    """
    cfg = get_config()
    # Потолок разрешения может быть свой у каждого инструмента: мелкий шрифт в
    # таблице требует больше пикселей, чем описание фотографии. Значение "auto"
    # выбирает потолок по плотности деталей (см. _auto_dimension).
    per_tool = cfg.get("max_dimension_by_tool") or {}
    raw_limit = per_tool.get(tool_name)
    jpeg_quality = cfg.get("jpeg_quality", 85)
    chunk_min = int(cfg.get("chunk_min_dimension", 0) or 0)
    overlap = float(cfg.get("chunk_overlap", 0.12))
    max_grid = max(2, int(cfg.get("chunk_max_grid", 2) or 2))

    img = _open_image(image_path)
    original_size = list(img.size)

    # Плотность меряем на сырой картинке, до предобработки: unsharp
    # подчёркивает границы и раздувает сигнал у сглаженного фото, а бюджет
    # решения должен опираться на то, что принес пользователь.
    adaptive_meta: dict = {}
    if raw_limit == "auto":
        max_dimension, adaptive_meta = _auto_dimension(img, cfg)
    else:
        max_dimension = int(raw_limit) if raw_limit else int(cfg.get("max_dimension", 1024))

    # Предобработка идёт до уменьшения: контраст растягивается по всей
    # гистограмме, а мелкие детали после уменьшения уже не вернуть.
    img, pre_info = apply_preprocessing(img, _preprocessing_settings(cfg))
    pre_steps = pre_info["applied"]

    tile_dimension = max(max_dimension, int(cfg.get("chunk_tile_dimension", 2048) or 2048))

    width, height = img.size
    budget = _tile_budget(cfg, tool_name)

    if chunk_min and max(width, height) >= chunk_min:
        cols, rows = plan_chunks(width, height, tile_dimension, max_grid)

        tiles, budget_info = _fit_tiles(img, cols, rows, overlap, budget)

        # Если плитки всё равно не влезают — не отправляем заведомо
        # непомещающийся запрос. Он не вернёт ошибку сразу: сервер возьмёт его
        # в работу и уйдёт в многосотсекундный таймаут. Цельная уменьшенная
        # копия читается лучше, чем набор слишком мелких кусков.
        if budget_info["within_budget"]:
            encoded = [_to_jpeg_base64(tile, jpeg_quality) for tile in tiles]
            return encoded, {
                "original_size": original_size,
                "new_size": list(tiles[0].size),
                "resized": False,
                "encoded_bytes": sum(len(e) for e in encoded),
                "chunks": len(encoded),
                "chunk_grid": [cols, rows],
                "vision_tokens": budget_info["vision_tokens"],
                "preprocessed": pre_steps,
                "max_dimension": max_dimension,
                **adaptive_meta,
                **budget_info,
            }

    img, resized = _downscale(img, max_dimension)
    encoded = [_to_jpeg_base64(img, jpeg_quality)]
    return encoded, {
        "original_size": original_size,
        "new_size": list(img.size),
        "resized": resized,
        "encoded_bytes": len(encoded[0]),
        "chunks": 1,
        "vision_tokens": estimate_vision_tokens(img.size[0], img.size[1]),
        "preprocessed": pre_steps,
        "max_dimension": max_dimension,
        **adaptive_meta,
    }


def build_completion_payload(
    user_prompt: str,
    image_base64: "str | list[str]",
    system_prompt: str = "",
    temperature: float = 0.3,
    top_p: float = 0.9,
    repeat_penalty: float = 1.15,
    n_predict: int = 4096,
) -> dict:
    """Пейлоад для /v1/chat/completions.

    Именно chat-эндпоинт: в /completion текущие сборки llama.cpp принимают
    image_data, но не подставляют картинку в контекст — модель отвечает
    «изображения нет». В OpenAI-совместимом виде картинка передаётся как
    data URI в image_url и работает штатно.
    """
    images = [image_base64] if isinstance(image_base64, str) else list(image_base64 or [])

    # Текст идёт первым, картинки следом в порядке плиток: при чанкинге это
    # сохраняет исходный порядок чтения страницы.
    content: list[dict] = [{"type": "text", "text": user_prompt}]
    for encoded in images:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
            }
        )

    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})

    return {
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": n_predict,
        "stream": False,
    }


def _extract_timings(data: dict) -> dict:
    """Достать prompt_tps / gen_tps из блока timings ответа llama-server."""
    timings = data.get("timings") or {}

    prompt_tps = 0.0
    gen_tps = 0.0

    prompt_per_second = timings.get("prompt_per_second")
    predicted_per_second = timings.get("predicted_per_second")
    if prompt_per_second:
        prompt_tps = round(float(prompt_per_second), 2)
    if predicted_per_second:
        gen_tps = round(float(predicted_per_second), 2)

    if not prompt_tps and timings.get("prompt_ms"):
        prompt_n = timings.get("prompt_n", 0) or 0
        if prompt_n:
            prompt_tps = round(prompt_n / (timings["prompt_ms"] / 1000), 2)
    if not gen_tps and timings.get("predicted_ms"):
        predicted_n = timings.get("predicted_n", 0) or 0
        if predicted_n:
            gen_tps = round(predicted_n / (timings["predicted_ms"] / 1000), 2)

    return {"prompt_tps": prompt_tps, "gen_tps": gen_tps}


def _strip_thinking(text: str) -> str:
    """Убрать теги <think> от thinking-моделей из финального ответа."""
    if "</think>" in text:
        _, _, after = text.partition("</think>")
        return after.strip()
    if "<think>" in text:
        _, _, after = text.partition("<think>")
        return after.strip()
    return text.strip()


def _base_url(host: str, port: int) -> str:
    return f"http://{host or '127.0.0.1'}:{port}"


def _post_completion(url: str, payload: dict, timeout: float) -> dict:
    """Один POST к chat-эндпоинту с приведением ошибок к единому типу."""
    response = requests.post(url, json=payload, timeout=timeout)
    if response.status_code != 200:
        body = response.text
        raise VisionError(
            message=f"llama-server returned status {response.status_code}: {body[:500]}",
            code="completion_error",
            details={"status_code": response.status_code, "response": body[:500]},
        )
    return response.json()


def completion(
    port: int = 8081,
    user_prompt: str = "",
    image_base64: str = "",
    system_prompt: str = "",
    temperature: float = 0.3,
    top_p: float = 0.9,
    repeat_penalty: float = 1.15,
    n_predict: int = 4096,
    host: str = "127.0.0.1",
    timeout: float | None = None,
    max_attempts: int = 2,
) -> dict:
    """Отправить запрос к llama-server и получить ответ с метриками.

    Thinking-модели (Qwen3VL-*-Thinking) кладут рассуждения в reasoning_content,
    а в content — только итоговый ответ. Если бюджет n_predict исчерпан на
    размышления, content придёт пустым — это отслеживается через finish_reason.
    """
    url = f"{_base_url(host, port)}/v1/chat/completions"
    payload = build_completion_payload(
        user_prompt=user_prompt,
        image_base64=image_base64,
        system_prompt=system_prompt,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        n_predict=n_predict,
    )
    if timeout is None:
        timeout = get_config().get("request_timeout_sec", 300)

    last_error: Exception | None = None

    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            start = time.time()
            data = _post_completion(url, payload, timeout)
            elapsed = time.time() - start

            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            usage = data.get("usage") or {}
            finish_reason = choice.get("finish_reason")

            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""

            return {
                "text": _strip_thinking(content),
                "reasoning": reasoning.strip(),
                "finish_reason": finish_reason,
                # "length" означает, что ответ обрезан по max_tokens.
                "stopped_limit": finish_reason == "length",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "wall_time_sec": round(elapsed, 3),
                **{
                    "prompt_tps": round(prompt_tokens / elapsed, 2) if elapsed > 0 else 0.0,
                    "gen_tps": round(completion_tokens / elapsed, 2) if elapsed > 0 else 0.0,
                },
            }

        except requests.exceptions.ConnectionError as exc:
            last_error = exc
            raise VisionError(
                message="Cannot connect to llama-server. Is it running?",
                code="connection_error",
                details={"url": url},
            ) from exc
        except requests.exceptions.Timeout as exc:
            last_error = exc
            if attempt >= max_attempts:
                raise VisionError(
                    message=f"llama-server request timed out after {timeout:.0f}s",
                    code="timeout_error",
                    details={"url": url, "timeout": timeout},
                ) from exc
        except VisionError:
            raise
        except Exception as exc:  # noqa: BLE001 — приводим к единому типу ошибки
            last_error = exc
            if attempt >= max_attempts:
                raise VisionError(
                    message=f"llama-server request failed: {exc}",
                    code="completion_error",
                    details={"url": url},
                ) from exc

        if attempt < max_attempts:
            time.sleep(1.0)

    raise VisionError(
        message=f"llama-server request failed: {last_error}",
        code="completion_error",
        details={"url": url},
    )


def health_check(port: int = 8081, host: str = "127.0.0.1", timeout: float = 5.0) -> bool:
    """Проверить здоровье llama-server через /health."""
    try:
        response = requests.get(f"{_base_url(host, port)}/health", timeout=timeout)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def get_model_props(port: int = 8081, host: str = "127.0.0.1", timeout: float = 5.0) -> dict[str, Any] | None:
    """Прочитать /props — сведения о загруженной модели (None если сервер не отвечает)."""
    try:
        response = requests.get(f"{_base_url(host, port)}/props", timeout=timeout)
        if response.status_code != 200:
            return None
        return response.json()
    except (requests.exceptions.RequestException, ValueError):
        return None


def read_log_tail(log_path: str | None, max_lines: int = LOG_TAIL_LINES) -> str:
    """Прочитать последние строки лог-файла llama-server для диагностики."""
    if not log_path:
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return ""
    return "".join(lines[-max_lines:]).strip()
