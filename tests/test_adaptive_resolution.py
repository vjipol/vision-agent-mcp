"""Адаптивное разрешение: детектор текстовости, режим auto, конфигурация.

Проверяется без GPU: детектор на синтетике, разбор "auto" в конфиге,
выбор потолка в prepare_image. Качество самого решения auto измеряется
этапом bench/run.py --stage adaptive на настоящей модели.
"""

import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bench import cases as cases_module  # noqa: E402
from vision_agent import config as config_module  # noqa: E402
from vision_agent.preprocess import detail_density  # noqa: E402


@pytest.fixture()
def corpus():
    return cases_module.ensure_images()


@pytest.fixture()
def clean_env(monkeypatch, tmp_path):
    """Конфиг без пользовательских переопределений, изолированный state_dir."""
    for key in list(__import__("os").environ):
        if key.startswith("VAM_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("VAM_STATE_DIR", str(tmp_path / "state"))
    config_module.reset_config()
    yield
    config_module.reset_config()


def _text_image(size=(1200, 900), font_size=24) -> Image.Image:
    """Документ с текстом: сильные грани на каждой букве."""
    from bench.hard_cases import load_font

    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = load_font(font_size)
    for i in range(12):
        draw.text((60, 40 + i * (font_size + 18)), "Строка проверки текста 12345", font=font, fill=(20, 20, 20))
    return img


def _smooth_image(size=(1200, 900)) -> Image.Image:
    """Сглаженный градиент без контуров: имитация размытого фото."""
    img = Image.new("RGB", size)
    px = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            px[x, y] = (40 + x * 180 // size[0], 60 + y * 120 // size[1], 100)
    return img.filter(__import__("PIL.ImageFilter", fromlist=["GaussianBlur"]).GaussianBlur(3))


class TestDetailDensity:
    """Детектор: текст высоко, сглаженное фото низко."""

    def test_text_image_scores_high(self):
        assert detail_density(_text_image()) > 0.02

    def test_smooth_image_scores_low(self):
        assert detail_density(_smooth_image()) < 0.002

    def test_document_corpus_above_photo(self, corpus):
        """Все документные классы корпуса дают больше сильных граней, чем сцена."""
        scene = detail_density(Image.open(corpus["scene"]))
        screenshot = detail_density(Image.open(corpus["screenshot"]))
        invoice = detail_density(Image.open(corpus["invoice"]))
        assert screenshot > scene
        assert invoice > scene

    def test_screenshot_above_decision_threshold(self, corpus):
        """Скриншот обязан попадать в «плотный» класс — ради него режим и сделан."""
        assert detail_density(Image.open(corpus["screenshot"])) >= 0.006

    def test_detector_is_cheap(self, corpus):
        """На большом документе детектор не должен есть секунды: решение
        принимается до кодирования, его цена обязана быть копеечной."""
        import time

        started = time.time()
        detail_density(Image.open(corpus["small_print"]))
        assert time.time() - started < 1.0

    def test_cmyk_image_handled(self):
        """CMYK-режим не должен ломать детектор (конвертация в L внутри)."""
        cmyk = _text_image().convert("CMYK")
        assert detail_density(cmyk) > 0.02


class TestAutoConfig:
    """Разбор "auto" в max_dimension_by_tool."""

    def test_auto_value_survives_config_parsing(self, clean_env, monkeypatch):
        monkeypatch.setenv("VAM_MAX_DIMENSION_BY_TOOL", "describe_image=auto,ocr_image=1024")
        config_module.reset_config()
        cfg = config_module.get_config()

        assert cfg["max_dimension_by_tool"]["describe_image"] == "auto"
        assert cfg["max_dimension_by_tool"]["ocr_image"] == 1024

    def test_adaptive_block_defaults(self, clean_env):
        cfg = config_module.get_config()
        adaptive = cfg["adaptive"]

        assert adaptive["enabled"] is False
        assert adaptive["photo_dimension"] == 1024
        assert adaptive["dense_dimension"] == 1536

    def test_adaptive_enabled_via_env(self, clean_env, monkeypatch):
        monkeypatch.setenv("VAM_ADAPTIVE", "1")
        config_module.reset_config()

        assert config_module.get_config()["adaptive"]["enabled"] is True


class TestPrepareImageAuto:
    """Выбор потолка в prepare_image при tool-лимите "auto"."""

    @pytest.fixture()
    def corpus_png(self, corpus, tmp_path):
        """Корпус в стационарных файлах (prepare_image читает путь)."""
        return corpus

    def _prepare(self, path, tool="describe_image"):
        from vision_agent.llm_client import prepare_image

        return prepare_image(str(path), tool)[1]

    def test_dense_image_bumps_to_dense_dimension(self, clean_env, monkeypatch, corpus_png):
        monkeypatch.setenv("VAM_MAX_DIMENSION_BY_TOOL", "describe_image=auto")
        monkeypatch.setenv("VAM_ADAPTIVE", "1")
        config_module.reset_config()

        meta = self._prepare(corpus_png["screenshot"])
        assert meta["resolution_mode"] == "auto"
        assert meta["chosen_dimension"] == 1536
        assert meta["detail_density"] is not None and meta["detail_density"] >= 0.006

    def test_smooth_scene_stays_on_photo_dimension(self, clean_env, monkeypatch, corpus_png):
        monkeypatch.setenv("VAM_MAX_DIMENSION_BY_TOOL", "describe_image=auto")
        monkeypatch.setenv("VAM_ADAPTIVE", "1")
        config_module.reset_config()

        meta = self._prepare(corpus_png["scene"])
        assert meta["resolution_mode"] == "auto"
        assert meta["chosen_dimension"] == 1024

    def test_disabled_auto_is_conservative(self, clean_env, monkeypatch, corpus_png):
        """Выключенный режим: auto трактуется как плотный потолок."""
        monkeypatch.setenv("VAM_MAX_DIMENSION_BY_TOOL", "describe_image=auto")
        monkeypatch.setenv("VAM_ADAPTIVE", "0")
        config_module.reset_config()

        meta = self._prepare(corpus_png["scene"])
        assert meta["resolution_mode"] == "auto_off"
        assert meta["chosen_dimension"] == 1536

    def test_fixed_limit_ignores_adaptive(self, clean_env, monkeypatch, corpus_png):
        monkeypatch.setenv("VAM_MAX_DIMENSION_BY_TOOL", "describe_image=1024")
        config_module.reset_config()

        meta = self._prepare(corpus_png["scene"])
        assert "resolution_mode" not in meta
        assert meta["max_dimension"] == 1024

    def test_small_image_not_upscaled(self, clean_env, monkeypatch, corpus_png):
        """Картинка меньше обоих потолков не увеличивается."""
        monkeypatch.setenv("VAM_MAX_DIMENSION_BY_TOOL", "describe_image=1536")
        config_module.reset_config()

        meta = self._prepare(corpus_png["scene"])
        assert meta["new_size"] == [800, 600]


class TestNewCoverageGenerators:
    """Генераторы рукописи, китайского чека и скриншота."""

    def test_generators_produce_images(self, tmp_path):
        from bench.hard_cases import make_cjk_receipt, make_handwritten, make_screenshot

        shot = make_screenshot(tmp_path / "screenshot.png")
        hand = make_handwritten(tmp_path / "handwritten.png")
        cjk = make_cjk_receipt(tmp_path / "cjk_receipt.png")

        for path in (shot, hand, cjk):
            img = Image.open(path)
            assert img.size[0] > 0 and img.size[1] > 0

    def test_expected_constants_are_distinct_values(self):
        from bench.hard_cases import CJK_RECEIPT_EXPECTED, HANDWRITTEN_EXPECTED, SCREENSHOT_EXPECTED

        for expected in (SCREENSHOT_EXPECTED, HANDWRITTEN_EXPECTED, CJK_RECEIPT_EXPECTED):
            values = list(expected.values())
            assert all(v.strip() for v in values)
            assert len(set(values)) == len(values)

    def test_multipage_case_present_in_corpus(self, corpus):
        from bench.cases import build_cases

        names = {c.name for c in build_cases()}
        assert {"ocr_multipage", "ocr_handwritten", "ocr_cjk_receipt",
                "analyze_screenshot", "describe_screenshot"} <= names
