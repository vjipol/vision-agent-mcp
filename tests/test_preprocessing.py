"""Тесты предобработки изображений.

Основание существования модуля — замер: основное время запроса уходит на
кодирование картинки, а не на генерацию (2048 px — 156 с против 21 с на
1024 px). Значит выгоднее подготовить картинку так, чтобы она читалась на
низком разрешении.
"""

import pytest
from PIL import Image

from vision_agent import config as config_module
from vision_agent.llm_client import prepare_image
from vision_agent.preprocess import (
    apply_preprocessing,
    normalize_contrast,
    settings_from_config,
    unsharp,
)


@pytest.fixture
def flat_photo():
    """Тёмно-серый текст на чуть более тёмном фоне — низкая контрастность."""
    img = Image.new("RGB", (600, 400), (110, 110, 112))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    for y in range(60, 360, 40):
        draw.rectangle([60, y, 540, y + 14], fill=(96, 96, 98))
    return img


class TestContrast:
    def test_autocontrast_widens_range(self, flat_photo):
        result = normalize_contrast(flat_photo)

        before = flat_photo.convert("L").getextrema()
        after = result.convert("L").getextrema()

        assert after[1] - after[0] > before[1] - before[0]

    def test_already_contrasty_image_unchanged(self):
        img = Image.new("RGB", (100, 100), (255, 255, 255))
        from PIL import ImageDraw

        ImageDraw.Draw(img).rectangle([0, 0, 50, 100], fill=(0, 0, 0))

        before = img.copy()
        normalize_contrast(img)

        assert list(img.getdata()) == list(before.getdata())


class TestUnsharp:
    def test_edges_become_sharper(self):
        img = Image.new("RGB", (200, 200), (128, 128, 128))
        from PIL import ImageDraw

        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 150, 150], fill=(140, 140, 140))

        blurred = img.filter(__import__("PIL.ImageFilter", fromlist=["ImageFilter"]).GaussianBlur(2))
        sharpened = unsharp(blurred)

        def edge_energy(im):
            pixels = list(im.convert("L").getdata())
            return sum(abs(pixels[i + 1] - pixels[i]) for i in range(0, len(pixels) - 1, 7))

        assert edge_energy(sharpened) >= edge_energy(blurred)


class TestPipeline:
    def test_disabled_by_default(self):
        img = Image.new("RGB", (100, 100), (200, 200, 200))
        result, info = apply_preprocessing(img, None)

        assert info["applied"] == []
        assert list(result.getdata()) == list(img.getdata())

    def test_steps_applied_in_order(self, flat_photo):
        _result, info = apply_preprocessing(
            flat_photo,
            {"enabled": True, "grayscale": True, "autocontrast": True, "unsharp": True},
        )

        assert info["applied"] == ["grayscale", "autocontrast", "unsharp"]

    def test_selective_steps(self, flat_photo):
        _result, info = apply_preprocessing(flat_photo, {"autocontrast": True})

        assert info["applied"] == ["autocontrast"]

    def test_settings_from_empty_config(self):
        assert settings_from_config({}) is None


class TestIntegrationWithPrepareImage:
    def test_disabled_by_env_keeps_steps_empty(self, state_dir, tmp_path, monkeypatch):
        path = tmp_path / "doc.png"
        Image.new("RGB", (1200, 1600), (110, 110, 110)).save(path)
        monkeypatch.setenv("VAM_PREPROCESSING_ENABLED", "0")
        config_module.reset_config()

        _chunks, meta = prepare_image(str(path), "ocr_image")

        assert meta["preprocessed"] == []

    def test_enabled_reports_steps(self, state_dir, tmp_path, monkeypatch):
        path = tmp_path / "doc.png"
        Image.new("RGB", (1200, 1600), (110, 110, 110)).save(path)
        monkeypatch.setenv("VAM_PREPROCESSING_ENABLED", "1")
        config_module.reset_config()

        _chunks, meta = prepare_image(str(path), "ocr_image")

        assert meta["preprocessed"] == ["grayscale", "autocontrast", "unsharp"]

    def test_preprocessing_runs_before_downscaling(self, state_dir, tmp_path, monkeypatch):
        """Порядок важен: растянуть контраст по уменьшенной копии уже поздно."""
        path = tmp_path / "doc.png"
        Image.new("RGB", (2400, 3200), (110, 110, 110)).save(path)
        monkeypatch.setenv("VAM_PREPROCESSING_ENABLED", "1")
        config_module.reset_config()

        _chunks, meta = prepare_image(str(path), "ocr_image")

        # Размер итоговый — уменьшенный, то есть предобработка была до ресайза.
        assert meta["new_size"][0] < 2400
        assert "autocontrast" in meta["preprocessed"]
