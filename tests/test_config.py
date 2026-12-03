"""Тесты загрузки конфигурации и переопределений VAM_*."""

from pathlib import Path

from vision_agent.config import (
    _PROJECT_ROOT,
    get_config,
    get_generation_params,
    reset_config,
    resolve_path,
)


def test_defaults_loaded_from_yaml(state_dir):
    cfg = get_config()

    assert cfg["model_name"] == "Qwen3VL-4B-Thinking-Q4_K_M"
    assert cfg["server_launch"]["port"] == 8081
    assert cfg["max_dimension"] == 1536
    assert cfg["jpeg_quality"] == 85
    assert cfg["degeneration_threshold"] == 0.05
    assert cfg["n_predict"] == 4096


def test_env_overrides_yaml(state_dir, monkeypatch):
    monkeypatch.setenv("VAM_PORT", "9999")
    monkeypatch.setenv("VAM_CTX", "4096")
    monkeypatch.setenv("VAM_AUTO_START", "0")
    monkeypatch.setenv("VAM_ALLOW_RAM_FALLBACK", "false")
    reset_config()

    cfg = get_config()

    assert cfg["server_launch"]["port"] == 9999
    assert cfg["server_launch"]["ctx"] == 4096
    assert cfg["server_launch"]["auto_start"] is False
    assert cfg["server_launch"]["allow_ram_fallback"] is False


def test_env_overrides_paths(state_dir, monkeypatch):
    monkeypatch.setenv("VAM_MODEL_PATH", r"I:\models\other.gguf")
    monkeypatch.setenv("VAM_MMPROJ_PATH", r"I:\models\other-mmproj.gguf")
    reset_config()

    cfg = get_config()

    assert cfg["server_launch"]["model_path"] == r"I:\models\other.gguf"
    assert cfg["server_launch"]["mmproj_path"] == r"I:\models\other-mmproj.gguf"


def test_yaml_paths_resolved_against_project_root(state_dir):
    """Относительные пути из config.yaml привязываются к корню проекта."""
    cfg = get_config()
    sl = cfg["server_launch"]

    for key in ("llama_bin", "model_path", "mmproj_path"):
        resolved = Path(sl[key])
        assert resolved.is_absolute(), f"{key} должен стать абсолютным"
        assert _PROJECT_ROOT in resolved.parents, f"{key} должен лежать внутри проекта"


def test_resolve_path_keeps_absolute_untouched():
    absolute = str(Path("I:/models/model.gguf").resolve()) if Path("I:/").exists() else r"I:\models\model.gguf"

    assert resolve_path(absolute) == absolute


def test_resolve_path_passes_through_empty():
    """Пустое значение значит «файл не задан» — превращать его в путь нельзя."""
    assert resolve_path("") == ""
    assert resolve_path(None) is None


def test_state_dir_defaults_to_project_relative(monkeypatch):
    """Каталог состояния не должен зависеть от текущего рабочего каталога."""
    monkeypatch.delenv("VAM_STATE_DIR", raising=False)
    monkeypatch.delenv("STATE_DIR", raising=False)
    reset_config()

    cfg = get_config()

    assert cfg["state_dir"].is_absolute()
    assert _PROJECT_ROOT in cfg["state_dir"].parents


def test_state_dir_env_absolute_is_respected(state_dir, monkeypatch):
    """Явный VAM_STATE_DIR — абсолютный путь пользователя, его не трогаем."""
    target = Path(state_dir)
    monkeypatch.setenv("VAM_STATE_DIR", str(target))
    reset_config()

    assert get_config()["state_dir"] == target.resolve()


def test_generation_params_read_from_extra_args(state_dir):
    """Параметры генерации берутся из строки запуска, а не из констант."""
    params = get_generation_params(get_config())

    assert params == {"temperature": 0.3, "top_p": 0.9, "repeat_penalty": 1.15}


def test_generation_params_env_override(state_dir, monkeypatch):
    monkeypatch.setenv("VAM_TEMPERATURE", "0.75")
    reset_config()

    params = get_generation_params(get_config())

    assert params["temperature"] == 0.75


def test_generation_params_ignore_non_numeric(state_dir, monkeypatch):
    """Мусор в extra_args не должен ронять конфиг — остаются дефолты."""

def test_generation_params_ignore_non_numeric(state_dir, monkeypatch):
    """Мусор в extra_args не должен ронять конфиг — остаются дефолты."""
    monkeypatch.setenv("VAM_STATE_DIR", str(state_dir))
    cfg = get_config()
    cfg["server_launch"]["extra_args"] = ["--temp", "не-число"]

    params = get_generation_params(cfg)

    assert params["temperature"] == 0.3


def test_state_dir_is_absolute(state_dir):
    assert get_config()["state_dir"].is_absolute()


def test_reset_config_clears_cache(state_dir, monkeypatch):
    get_config()
    monkeypatch.setenv("VAM_PORT", "7777")
    reset_config()

    assert get_config()["server_launch"]["port"] == 7777
