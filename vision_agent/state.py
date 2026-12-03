"""Управление состоянием: кэш, runs.jsonl, server_state.json."""

import hashlib
import json
import os
import time
from pathlib import Path

from .config import get_config, get_generation_params

# Версия пайплайна: меняется при правках промптов/парсинга и инвалидирует кэш
AGENT_VERSION = "v2"


def _state_dir() -> Path:
    """Получить директорию состояния."""
    state_path = get_config()["state_dir"]
    state_path.mkdir(parents=True, exist_ok=True)
    return state_path


def _model_signature() -> str:
    """Подпись модели и параметров генерации — часть ключа кэша."""
    cfg = get_config()
    gen = get_generation_params(cfg)
    return "|".join(
        [
            str(cfg.get("model_name", "")),
            str(cfg.get("n_predict", "")),
            f"t={gen['temperature']}",
            f"p={gen['top_p']}",
            f"rp={gen['repeat_penalty']}",
            f"img={cfg.get('max_dimension', 1024)}q{cfg.get('jpeg_quality', 85)}",
        ]
    )


def file_content_hash(path: str | Path) -> str:
    """SHA-256 содержимого файла (для ключа кэша)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(image_path: str, content_hash: str | None = None, tool: str = "analyze_image") -> str:
    """Ключ кэша: SHA-256 от пути + хеша содержимого + инструмента + модели + версии агента."""
    key_data = f"{image_path}|{content_hash or ''}|{tool}|{_model_signature()}|{AGENT_VERSION}"
    return hashlib.sha256(key_data.encode("utf-8")).hexdigest()


def _cache_enabled() -> bool:
    """Кэш отключается переменной VAM_CACHE_ENABLED=0 (без перезапуска)."""
    raw = os.environ.get("VAM_CACHE_ENABLED")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _cache_env_int(name: str) -> int | None:
    """Целочисленная переменная кэша или None."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _prune_cache() -> None:
    """Убрать устаревшие записи: TTL и потолок количества (VAM_CACHE_TTL_DAYS / _MAX_ENTRIES)."""
    cache_dir = _state_dir() / "cache"
    if not cache_dir.is_dir():
        return

    ttl_days = _cache_env_int("VAM_CACHE_TTL_DAYS")
    now = time.time()
    if ttl_days:
        cutoff = now - ttl_days * 86400
        for path in cache_dir.glob("*.json"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                continue

    max_entries = _cache_env_int("VAM_CACHE_MAX_ENTRIES")
    if max_entries is not None and max_entries >= 0:
        files = sorted(
            cache_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        for path in files[max(max_entries, 0):]:
            try:
                path.unlink()
            except OSError:
                continue


def cache_stats() -> dict:
    """Сводка по кэшу: число записей и включён ли он."""
    cache_dir = _state_dir() / "cache"
    entries = len(list(cache_dir.glob("*.json"))) if cache_dir.is_dir() else 0
    return {"entries": entries, "enabled": _cache_enabled()}


def cache_get(image_path: str, content_hash: str | None = None, tool: str = "analyze_image") -> dict | None:
    """Получить результат из кэша по ключу."""
    if not _cache_enabled():
        return None

    cache_file = _state_dir() / "cache" / f"{cache_key(image_path, content_hash, tool)}.json"

    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def cache_set(
    image_path: str,
    content_hash: str | None,
    tool: str,
    data: dict,
) -> None:
    """Сохранить результат в кэш."""
    if not _cache_enabled():
        return

    cache_dir = _state_dir() / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key(image_path, content_hash, tool)}.json"

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    _prune_cache()


def cache_exists(image_path: str, content_hash: str | None = None, tool: str = "analyze_image") -> bool:
    """Проверить наличие записи в кэше."""
    return cache_get(image_path, content_hash, tool) is not None


def log_run(metrics: dict) -> None:
    """Записать метрики запуска в runs.jsonl."""
    entry = {"timestamp": time.time(), **metrics}

    with open(_state_dir() / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def save_server_state(state_data: dict) -> None:
    """Сохранить состояние сервера в server_state.json."""
    with open(_state_dir() / "server_state.json", "w", encoding="utf-8") as f:
        json.dump(state_data, f, ensure_ascii=False, indent=2)


def load_server_state() -> dict | None:
    """Загрузить состояние сервера из server_state.json."""
    state_file = _state_dir() / "server_state.json"

    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def clear_server_state() -> None:
    """Очистить состояние сервера."""
    state_file = _state_dir() / "server_state.json"
    if state_file.exists():
        state_file.unlink()
