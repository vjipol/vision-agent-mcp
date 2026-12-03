"""CPU-проб OCR-движков на корпусе проекта: PP-OCRv5 и Surya 2.

Задача — сравнить читаемость с Qwen3VL-4B на тех же кейсах:
invoice, table, dense_table, cjk_receipt, handwritten.
Запуск: python -X utf8 bench/probe_ocr_engines.py [engine] [case ...]
Без аргументов — все движки на всех кейсах.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Проб задаёт режимы до импорта движков: оба выбирают устройство/экзекутор
# по переменным окружения при первом создании объекта.
os.environ["TORCH_DEVICE"] = "cpu"  # Surya: форсируем CPU, чтобы не захватывал CUDA
os.environ["SURYA_INFERENCE_BACKEND"] = "llamacpp"  # без docker/vllm: сервер на llama.cpp
os.environ.setdefault("LLAMA_CPP_BINARY", "llama-server")  # путь к llama-server в PATH или полный
os.environ["FLAGS_use_pir_api"] = "0"  # paddlepaddle 3.3.1: PIR-экзекутор ломает PP-OCRv6

from PIL import Image

from bench.cases import (  # noqa: E402
    CJK_RECEIPT_EXPECTED,
    DENSE_TABLE_EXPECTED,
    HANDWRITTEN_EXPECTED,
    INVOICE_FIELDS,
    TABLE_EXPECTED,
    ensure_images,
    score_fields,
)

CORPUS = {
    "ocr_invoice": ("invoice", INVOICE_FIELDS),
    "extract_table": ("table", TABLE_EXPECTED),
    "table_dense": ("dense_table", DENSE_TABLE_EXPECTED),
    "ocr_cjk_receipt": ("cjk_receipt", CJK_RECEIPT_EXPECTED),
    "ocr_handwritten": ("handwritten", HANDWRITTEN_EXPECTED),
}


def _expected(case: str) -> dict[str, str]:
    """Эталоны бывают двух видов: словарь «поле: значение» и список строк."""
    src = CORPUS[case][1]
    if isinstance(src, dict):
        return {str(k): str(v) for k, v in src.items()}
    return {f"line_{i}": v for i, v in enumerate(src)}


# --- PP-OCRv5 ---------------------------------------------------------------

_PADDLE_CACHE: dict[str, object] = {}


def paddle_predict(path: Path, lang: str) -> str:
    from paddleocr import PaddleOCR

    key = f"paddle:{lang}"
    if key not in _PADDLE_CACHE:
        _PADDLE_CACHE[key] = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,  # paddle 3.3.1: oneDNN-экзекутор падает на PP-OCRv5/v6
        )
    result = _PADDLE_CACHE[key].predict(str(path))
    lines: list[str] = []
    for page in result:
        # OCRResult — dict-подобный: rec_texts / rec_scores
        texts = page["rec_texts"] if "rec_texts" in page else page.json.get("rec_texts", [])
        for text in texts:
            lines.append(str(text))
    return "\n".join(lines)


# --- Surya 2 ----------------------------------------------------------------

_SURYA_CACHE: dict[str, object] = {}


def surya_predict(path: Path) -> str:
    from surya.recognition import RecognitionPredictor

    if "rec" not in _SURYA_CACHE:
        _SURYA_CACHE["rec"] = RecognitionPredictor()
    image = Image.open(path).convert("RGB")
    rec = _SURYA_CACHE["rec"]
    # full_page=True: без layout-детекции, один запрос на страницу —
    # это точный путь Surya 2 (block-режим требует ещё DetectionPredictor).
    predictions = rec([image], full_page=True)
    texts = []
    for pred in predictions:
        # PageOCRResult: строки живут в text_lines
        if hasattr(pred, "text_lines"):
            texts.extend(getattr(line, "text", "") for line in pred.text_lines)
        elif hasattr(pred, "text"):
            texts.append(pred.text)
        else:
            texts.append(str(pred))
    return "\n".join(t for t in texts if t)


def main() -> None:
    engines = [a for a in sys.argv[1:] if a in ("paddle", "surya")] or ["paddle", "surya"]
    cases = [a for a in sys.argv[1:] if a in CORPUS] or list(CORPUS)
    images = ensure_images()

    for engine in engines:
        for case in cases:
            fname = CORPUS[case][0]
            path = images[fname]
            lang = "ch" if case == "ocr_cjk_receipt" else "ru"
            t0 = time.time()
            try:
                if engine == "paddle":
                    text = paddle_predict(path, lang)
                else:
                    text = surya_predict(path)
                dt = time.time() - t0
                s = score_fields(text, _expected(case))
                print(
                    f"{engine:6s} {case:16s} score={s['score']:.2f} "
                    f"hits={s['hits']}/{s['total']} {dt:6.1f} с",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001 — проб должен падать мягко
                print(f"{engine:6s} {case:16s} FAIL {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
