"""Общие фикстуры: изолированный state_dir, тестовые изображения, сброс кэша конфига."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision_agent import config as config_module  # noqa: E402
from vision_agent import model_server as model_server_module  # noqa: E402


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    """Изолированный каталог состояния на время теста."""
    monkeypatch.setenv("VAM_STATE_DIR", str(tmp_path / ".vision"))
    config_module.reset_config()
    yield tmp_path / ".vision"
    config_module.reset_config()


@pytest.fixture(autouse=True)
def reset_server_state():
    """Сбросить внутреннее состояние model_server между тестами."""
    model_server_module._server_state.update(
        {"running": False, "pid": None, "mode": None, "start_time": None, "log_path": None}
    )
    model_server_module._process = None
    model_server_module._last_start_error = None
    yield
    model_server_module._server_state.update(
        {"running": False, "pid": None, "mode": None, "start_time": None, "log_path": None}
    )
    model_server_module._process = None


@pytest.fixture
def sample_image(tmp_path):
    """Простое RGB-изображение 64x48."""
    from PIL import Image

    path = tmp_path / "sample.png"
    Image.new("RGB", (64, 48), (200, 30, 30)).save(path)
    return str(path)


@pytest.fixture
def large_image(tmp_path):
    """Изображение 2000x1500 — для проверки ресайза."""
    from PIL import Image

    path = tmp_path / "large.png"
    Image.new("RGB", (2000, 1500), (10, 120, 200)).save(path)
    return str(path)


@pytest.fixture
def cfg(state_dir):
    """Актуальная конфигурация агента."""
    return config_module.get_config()

