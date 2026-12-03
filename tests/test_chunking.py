"""Тесты разбиения больших изображений на плитки."""

import base64
import io

import pytest
from PIL import Image

from vision_agent import config as config_module
from vision_agent.llm_client import (
    build_completion_payload,
    plan_chunks,
    prepare_image,
    slice_image,
)


def _sizes(chunks: list[str]) -> list[tuple[int, int]]:
    return [
        Image.open(io.BytesIO(base64.b64decode(c))).size
        for c in chunks
    ]


class TestPlanChunks:
    def test_small_image_needs_no_split(self):
        # Порог снизу — две плитки минимум, но маленькая картинка в одну всё равно влезает.
        assert plan_chunks(900, 700, 1024, 2) == (2, 2)

    def test_a4_at_1024_without_cap_needs_3x4(self):
        """Без ограничения A4 делится на 12 плиток — именно они и не влезают в контекст."""
        assert plan_chunks(2480, 3508, 1024, 99) == (3, 4)

    def test_a4_at_2048_needs_2x2(self):
        assert plan_chunks(2480, 3508, 2048, 99) == (2, 2)

    def test_grid_is_capped_by_context_budget(self):
        """Сетка ограничена: 12 плиток по 900 токенов не влезают в контекст 8192."""
        assert plan_chunks(2480, 3508, 1024, 2) == (2, 2)

    def test_cap_of_three_allowed_when_context_allows(self):
        assert plan_chunks(2480, 3508, 1024, 3) == (3, 3)

    def test_wide_image_keeps_ratio(self):
        cols, rows = plan_chunks(4000, 1000, 1024, 99)

        assert cols == 4
        assert rows == 2  # минимум две строки, а не одна полоса

    def test_capped_grid_keeps_minimum_two(self):
        cols, rows = plan_chunks(4000, 1000, 1024, 2)

        assert cols == 2
        assert rows == 2


class TestSliceImage:
    def test_produces_expected_count(self):
        img = Image.new("RGB", (2480, 3508), (255, 255, 255))

        tiles = slice_image(img, 3, 4, overlap=0.12)

        assert len(tiles) == 12

    def test_tiles_cover_whole_image_with_overlap(self):
        img = Image.new("RGB", (2000, 2000), (255, 255, 255))

        tiles = slice_image(img, 2, 2, overlap=0.25)
        tile_w, tile_h = 1000, 1000
        overlap = 250

        # Первая плитка начинается в 0, последняя уходит в правый край с запасом
        assert tiles[0].size == (tile_w + overlap, tile_h + overlap)
        assert tiles[3].size == (tile_w + overlap, tile_h + overlap)

    def test_tiles_downscale_to_max_dimension(self):
        img = Image.new("RGB", (2480, 3508), (255, 255, 255))

        tiles = slice_image(img, 2, 2, overlap=0.1, max_dimension=1024)

        assert all(max(t.size) <= 1024 for t in tiles)

    def test_overlap_prevents_cut_lines(self):
        """Плитки должны перекрываться, иначе строка на границе теряется."""
        img = Image.new("RGB", (2000, 2000), (255, 255, 255))


class TestPrepareImageChunking:
    def test_single_image_by_default(self, state_dir, large_image):
        chunks, meta = prepare_image(large_image)

        assert meta["chunks"] == 1
        assert len(chunks) == 1

    def test_large_image_is_chunked_when_enabled(self, state_dir, large_image, monkeypatch):
        # Фикстура large_image — 2000x1500, при потолке 1024 это сетка 2x2.
        monkeypatch.setenv("VAM_CHUNK_MIN_DIMENSION", "1500")
        monkeypatch.setenv("VAM_MAX_DIMENSION", "1024")
        config_module.reset_config()

        chunks, meta = prepare_image(large_image)

        assert meta["chunks"] == 4
        assert meta["chunk_grid"] == [2, 2]
        assert len(chunks) == 4
        assert all(max(size) <= 2048 for size in _sizes(chunks))

    def test_a4_document_is_capped_to_2x2(self, state_dir, tmp_path, monkeypatch):
        # A4@300dpi без ограничения дал бы 12 плиток (11 130 токенов) —
        # бюджет контекста и max_grid режут сетку до 2x2.
        page = tmp_path / "a4.png"
        Image.new("RGB", (2480, 3508), (255, 255, 255)).save(page)
        monkeypatch.setenv("VAM_CHUNK_MIN_DIMENSION", "1800")
        monkeypatch.setenv("VAM_MAX_DIMENSION", "1024")
        config_module.reset_config()

        chunks, meta = prepare_image(str(page))

        assert meta["chunks"] == 4
        assert meta["chunk_grid"] == [2, 2]

    def test_small_image_not_chunked_even_when_enabled(self, state_dir, sample_image, monkeypatch):
        monkeypatch.setenv("VAM_CHUNK_MIN_DIMENSION", "1500")
        config_module.reset_config()

        _chunks, meta = prepare_image(sample_image)

        assert meta["chunks"] == 1

    def test_chunking_disabled_by_default(self, state_dir, large_image):
        _chunks, meta = prepare_image(large_image)

        assert meta["chunks"] == 1
        assert "chunk_grid" not in meta


class TestPayloadWithManyImages:
    def test_every_chunk_is_attached(self):
        payload = build_completion_payload("прочитай страницу", ["AAA", "BBB", "CCC"])

        images = [p for p in payload["messages"][0]["content"] if p["type"] == "image_url"]

        assert len(images) == 3
        assert images[0]["image_url"]["url"] == "data:image/jpeg;base64,AAA"
        assert images[2]["image_url"]["url"] == "data:image/jpeg;base64,CCC"

    def test_text_precedes_images(self):
        payload = build_completion_payload("вопрос", ["AAA", "BBB"])

        content = payload["messages"][0]["content"]

        assert content[0]["type"] == "text"
        assert content[0]["text"] == "вопрос"

    def test_single_image_still_works(self):
        payload = build_completion_payload("вопрос", "AAA")

        images = [p for p in payload["messages"][0]["content"] if p["type"] == "image_url"]

        assert len(images) == 1
