"""Загрузка конфигурации из config.yaml + переопределение переменными окружения VAM_*."""

import os
from pathlib import Path
from typing import Any

import yaml

# Корень проекта: все относительные пути в config.yaml привязываются к нему,
# поэтому проект работает из любого каталога и не зависит от машины автора.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Путь к config.yaml (относительно корня проекта)
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"

# Кэш конфигурации
_config_cache: dict | None = None

# Значения по умолчанию для параметров генерации, если они не заданы в extra_args
DEFAULT_GENERATION = {
    "temperature": 0.3,
    "top_p": 0.9,
    "repeat_penalty": 1.15,
}

_TRUTHY = ("true", "1", "yes", "on")


def _get_env(key: str, default: Any = None, cast=None) -> Any:
    """Получить переменную окружения VAM_<KEY> с опциональным приведением типа."""
    value = os.environ.get(f"VAM_{key}", os.environ.get(key))
    if value is None:
        return default
    if cast is not None and value != "":
        return cast(value)
    return value


def _env_bool(key: str) -> bool | None:
    """Прочитать булеву переменную окружения (None если не задана)."""
    value = _get_env(key)
    if value is None or value == "":
        return None
    return str(value).strip().lower() in _TRUTHY


def resolve_path(value: str | None) -> str | None:
    """Привязать относительный путь к корню проекта.

    Абсолютные пути и пути из переменных окружения не трогаем: они заданы
    пользователем осознанно. Пустое значение пропускаем — вызывающий код
    трактует его как «файл не задан».
    """
    if not value:
        return value
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((_PROJECT_ROOT / path).resolve())


def _load_config() -> dict:
    """Загрузить config.yaml."""
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _split_arg_name(arg: str) -> tuple[str | None, str | None]:
    """Разделить элемент extra_args на (имя флага, значение).

    Возвращает (None, None) для значений, которые не являются флагами.
    """
    if not isinstance(arg, str):
        return None, None
    text = arg.strip()
    if not text.startswith("-"):
        return None, None
    if "=" in text:
        name, _, value = text.partition("=")
        return name, value
    return text, None


def get_generation_params(cfg: dict | None = None) -> dict[str, float]:
    """Параметры генерации из server_launch.extra_args.

    Единый источник истины: значения приходят из той же строки запуска,
    что и сам llama-server, поэтому клиент и сервер не расходятся.
    """
    params = dict(DEFAULT_GENERATION)
    if cfg is None:
        cfg = get_config()

    extra_args = cfg.get("server_launch", {}).get("extra_args", []) or []
    i = 0
    while i < len(extra_args):
        name, inline_value = _split_arg_name(extra_args[i])
        value = inline_value
        if name in ("--temp", "--temperature") and value is None:
            value = extra_args[i + 1] if i + 1 < len(extra_args) else None
        elif name == "--top-p" and value is None:
            value = extra_args[i + 1] if i + 1 < len(extra_args) else None
        elif name == "--repeat-penalty" and value is None:
            value = extra_args[i + 1] if i + 1 < len(extra_args) else None

        if name and value is not None:
            key = {
                "--temp": "temperature",
                "--temperature": "temperature",
                "--top-p": "top_p",
                "--repeat-penalty": "repeat_penalty",
            }.get(name)
            if key:
                try:
                    params[key] = float(value)
                except (TypeError, ValueError):
                    pass
        i += 1

    # Явные переопределения из окружения
    for key, env_key, cast in (
        ("temperature", "TEMPERATURE", float),
        ("top_p", "TOP_P", float),
        ("repeat_penalty", "REPEAT_PENALTY", float),
    ):
        override = _get_env(env_key, cast=cast)
        if override is not None:
            params[key] = override

    return params


def get_config() -> dict:
    """Получить конфигурацию с переопределением из переменных окружения."""
    global _config_cache

    if _config_cache is not None:
        return _config_cache

    raw = _load_config()
    cfg: dict[str, Any] = {}

    # --- model ---
    model_raw = raw.get("model", {}) or {}
    cfg["model_name"] = _get_env("MODEL_NAME") or model_raw.get("name", "Qwen3VL-4B-Thinking-Q4_K_M")
    cfg["expected_substring"] = _get_env("EXPECTED_SUBSTRING") or model_raw.get("expected_substring", "")
    cfg["n_predict"] = int(_get_env("N_PREDICT", model_raw.get("n_predict", 2048), int))
    image_max = _get_env("IMAGE_MAX_TOKENS", model_raw.get("image_max_tokens"), int)
    cfg["image_max_tokens"] = int(image_max) if image_max else 0
    cfg["request_timeout_sec"] = float(
        _get_env("REQUEST_TIMEOUT_SEC", model_raw.get("request_timeout_sec", 600), float)
    )

    # --- server_launch ---
    sl_raw = raw.get("server_launch", {}) or {}
    sl = dict(sl_raw)

    for cfg_key, env_key in (
        ("llama_bin", "LLAMA_BIN"),
        ("model_path", "MODEL_PATH"),
        ("mmproj_path", "MMPROJ_PATH"),
        ("host", "HOST"),
    ):
        value = _get_env(env_key) or sl_raw.get(cfg_key)
        if value is not None:
            sl[cfg_key] = value if cfg_key == "host" else resolve_path(value)

    sl["port"] = int(_get_env("PORT", sl_raw.get("port", 8081), int))
    sl["ctx"] = int(_get_env("CTX", sl_raw.get("ctx", 8192), int))
    sl["gpu_layers"] = int(_get_env("GPU_LAYERS", sl_raw.get("gpu_layers", 99), int))
    sl["startup_timeout_sec"] = float(
        _get_env("STARTUP_TIMEOUT_SEC", sl_raw.get("startup_timeout_sec", 300), float)
    )
    sl["health_poll_sec"] = float(_get_env("HEALTH_POLL_SEC", sl_raw.get("health_poll_sec", 1.0), float))

    for cfg_key, env_key, default in (
        ("auto_start", "AUTO_START", True),
        ("allow_ram_fallback", "ALLOW_RAM_FALLBACK", True),
        ("keep_alive_on_exit", "KEEP_ALIVE_ON_EXIT", True),
        ("detect_model_mismatch", "DETECT_MODEL_MISMATCH", True),
    ):
        env_value = _env_bool(env_key)
        sl[cfg_key] = sl_raw.get(cfg_key, default) if env_value is None else env_value

    detach_env = _get_env("DETACH_FROM_JOB")
    sl["detach_from_job"] = detach_env if detach_env else sl_raw.get("detach_from_job", "auto")

    cfg["server_launch"] = sl

    # --- image_processing ---
    ip_raw = raw.get("image_processing", {}) or {}
    # Явная переменная окружения перекрывает всё, включая индивидуальные
    # лимиты инструментов: иначе VAM_MAX_DIMENSION молча ничего не делает,
    # как только в конфиге появится max_dimension_by_tool.
    global_override = _get_env("MAX_DIMENSION")
    cfg["max_dimension"] = int(global_override or ip_raw.get("max_dimension", 1024))

    per_tool = {}
    for tool, value in (ip_raw.get("max_dimension_by_tool", {}) or {}).items():
        if value == "auto":
            per_tool[tool] = "auto"
        else:
            per_tool[tool] = int(value)
    env_tool = _get_env("MAX_DIMENSION_BY_TOOL")
    if env_tool:
        # Формат: extract_table=1536,ocr_image=1024,describe_image=auto
        for pair in env_tool.split(","):
            name, _, limit = pair.partition("=")
            if name.strip() and limit.strip():
                per_tool[name.strip()] = "auto" if limit.strip() == "auto" else int(limit)
    cfg["max_dimension_by_tool"] = {} if global_override else per_tool
    cfg["jpeg_quality"] = int(_get_env("JPEG_QUALITY", ip_raw.get("jpeg_quality", 85), int))

    # --- adaptive resolution ---
    # Значение "auto" в max_dimension_by_tool: потолок выбирается по доле
    # сильных граней на миниатюре — фото остаётся на дешёвом потолке, документ
    # со скриншотом/текстом поднимается до плотного. По умолчанию выключен:
    # порог разведён на синтетическом корпусе и требует проверки на своих
    # фотографиях (см. preprocess.detail_density).
    ad_raw = ip_raw.get("adaptive", {}) or {}
    cfg["adaptive"] = {
        "enabled": _env_bool("ADAPTIVE") if _env_bool("ADAPTIVE") is not None else ad_raw.get("enabled", False),
        "photo_dimension": int(_get_env("ADAPTIVE_PHOTO_DIMENSION", ad_raw.get("photo_dimension", 1024), int)),
        "dense_dimension": int(_get_env("ADAPTIVE_DENSE_DIMENSION", ad_raw.get("dense_dimension", 1536), int)),
        "dense_threshold": float(
            _get_env("ADAPTIVE_DENSE_THRESHOLD", ad_raw.get("dense_threshold", 0.006), float)
        ),
    }
    pre_raw = raw.get("preprocessing", {}) or {}
    pre_enabled = _env_bool("PREPROCESSING_ENABLED")
    cfg["preprocessing"] = dict(pre_raw)
    cfg["preprocessing"]["enabled"] = (
        pre_raw.get("enabled", False) if pre_enabled is None else pre_enabled
    )

    cfg["chunk_min_dimension"] = int(
        _get_env("CHUNK_MIN_DIMENSION", ip_raw.get("chunk_min_dimension", 0), int)
    )
    cfg["chunk_overlap"] = float(_get_env("CHUNK_OVERLAP", ip_raw.get("chunk_overlap", 0.12), float))
    cfg["chunk_max_grid"] = int(
        _get_env("CHUNK_MAX_GRID", ip_raw.get("chunk_max_grid", 2), int)
    )
    cfg["chunk_tile_dimension"] = int(
        _get_env("CHUNK_TILE_DIMENSION", ip_raw.get("chunk_tile_dimension", 2048), int)
    )

    # --- degeneration ---
    deg_raw = raw.get("degeneration", {}) or {}
    cfg["degeneration_threshold"] = float(
        _get_env("DEGENERATION_THRESHOLD", deg_raw.get("threshold", 0.05), float)
    )
    cfg["degeneration_ngram_size"] = int(
        _get_env("DEGENERATION_NGRAM_SIZE", deg_raw.get("ngram_size", 4), int)
    )
    cfg["degeneration_min_repeat_count"] = int(
        _get_env("DEGENERATION_MIN_REPEAT_COUNT", deg_raw.get("min_repeat_count", 3), int)
    )
    cfg["degeneration_min_words"] = int(
        _get_env("DEGENERATION_MIN_WORDS", deg_raw.get("min_words", 24), int)
    )
    cfg["degeneration_structured_tolerance"] = float(
        _get_env("DEGENERATION_STRUCTURED_TOLERANCE", deg_raw.get("structured_tolerance", 3.0), float)
    )
    cfg["retry_temperature_delta"] = float(
        _get_env("RETRY_TEMPERATURE_DELTA", deg_raw.get("retry_temperature_delta", 0.15), float)
    )
    cfg["retry_repeat_penalty_delta"] = float(
        _get_env("RETRY_REPEAT_PENALTY_DELTA", deg_raw.get("retry_repeat_penalty_delta", 0.05), float)
    )
    cfg["min_response_tokens"] = int(
        _get_env("MIN_RESPONSE_TOKENS", deg_raw.get("min_response_tokens", 20), int)
    )
    cfg["max_retries"] = int(_get_env("MAX_RETRIES", deg_raw.get("max_retries", 2), int))
    cfg["short_answer_min_prompt_tokens"] = int(
        _get_env("SHORT_ANSWER_MIN_PROMPT_TOKENS", deg_raw.get("short_answer_min_prompt_tokens", 100), int)
    )

    # --- state_dir ---
    # Относительный state_dir тоже привязывается к корню проекта, иначе кэш и
    # логи разъезжаются при запуске из другого каталога.
    state_dir = _get_env("STATE_DIR") or raw.get("state_dir", ".vision")
    cfg["state_dir"] = Path(resolve_path(state_dir)).resolve()

    # --- cache ---
    # Настройки читаются напрямую в state._cache_settings(), где их можно
    # переопределить переменными VAM_CACHE_* без перезагрузки конфига.
    cache_raw = raw.get("cache", {}) or {}
    cfg["cache"] = {
        "enabled": cache_raw.get("enabled", True),
        "ttl_days": cache_raw.get("ttl_days", 30),
        "max_entries": cache_raw.get("max_entries", 500),
    }

    cfg["_config_path"] = str(_CONFIG_PATH)
    _config_cache = cfg
    return cfg


def reset_config():
    """Сбросить кэш конфигурации (для тестов)."""
    global _config_cache
    _config_cache = None

