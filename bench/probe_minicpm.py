"""CPU-проб MiniCPM-V-4.7-1B на OCR-корпусе проекта.

Задача — проверить, перекрывает ли MiniCPM пробелы Paddle (таблицы) и
сравнить читаемость с Paddle/Surya на тех же 5 кейсах.
Запуск: python -X utf8 bench/probe_minicpm.py [--port 8901] [case ...]
Сервер должен быть уже запущен (llama-server с mmproj).
"""
from __future__ import annotations

import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.cases import (  # noqa: E402
    CJK_RECEIPT_EXPECTED,
    HANDWRITTEN_EXPECTED,
    INVOICE_FIELDS,
    TABLE_EXPECTED,
    ensure_images,
    score_fields,
    squash,
)
from bench.hard_cases import DENSE_TABLE_EXPECTED  # noqa: E402

TABLE_CASES = {"extract_table": TABLE_EXPECTED, "table_dense": DENSE_TABLE_EXPECTED}

CORPUS = {
    "ocr_invoice": ("invoice", INVOICE_FIELDS),
    "extract_table": ("table", TABLE_EXPECTED),
    "table_dense": ("dense_table", DENSE_TABLE_EXPECTED),
    "ocr_cjk_receipt": ("cjk_receipt", CJK_RECEIPT_EXPECTED),
    "ocr_handwritten": ("handwritten", HANDWRITTEN_EXPECTED),
}


def parse_markdown_table(text: str) -> list[dict[str, str]]:
    """Извлечь строки markdown-таблицы из сырого вывода модели.

    Строки, начинающиеся с '|', разбиваются по '|', разделительные
    строки (---) отбрасываются. Возвращает список словарей.
    """
    rows: list[dict[str, str]] = []
    headers: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells if c):
            continue  # разделительная строка
        if not headers:
            headers = cells
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


PROMPT = (
    "Extract all text from the image. If the image contains a table, "
    "output it as markdown table preserving rows and columns. "
    "Output only the extracted content, no explanations."
)


def _expected(case: str) -> dict[str, str]:
    src = CORPUS[case][1]
    if isinstance(src, dict):
        return {str(k): str(v) for k, v in src.items()}
    return {f"line_{i}": v for i, v in enumerate(src)}


def query_minicpm(port: int, image_path: Path, prompt: str = PROMPT) -> tuple[str, float]:
    """Отправить картинку в llama-server (OpenAI-compat /v1/chat/completions)."""
    b64 = base64.b64encode(image_path.read_bytes()).decode()
    t0 = time.perf_counter()
    payload = {
        "model": "minicpm",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read())
    elapsed = time.perf_counter() - t0
    return data["choices"][0]["message"]["content"] or "", elapsed


def main() -> None:
    port = 8901
    argv = sys.argv[1:]
    if argv and argv[0] == "--port":
        port = int(argv[1])
        argv = argv[2:]
    cases = argv or list(CORPUS)
    images = ensure_images()
    for case in cases:
        key, expected_raw = CORPUS[case]
        exp = _expected(case)
        path = images[key]
        try:
            text, dt = query_minicpm(port, path)
        except Exception as e:  # noqa: BLE001
            print(f"{case:18s} FAIL {e}")
            continue
        if case in TABLE_CASES:
            # Табличное ожидание (list[dict]): строка засчитывается, если все
            # её значения найдены в сыром markdown-выводе модели. Это чинит
            # прежний артефакт 0.00, когда score_fields получил dict вместо
            # строки и не мог сопоставить его с текстом.
            expected_rows = TABLE_CASES[case]
            matched = 0
            details = {}
            squashed = squash(text)
            for i, er in enumerate(expected_rows):
                ok = all(squash(str(v)) in squashed for v in er.values())
                name = next(iter(er.values()), f"row_{i}")
                details[str(name)] = ok
                matched += int(ok)
            total = len(expected_rows)
            ok = matched
            score = matched / total if total else 0.0
        else:
            scores = score_fields(text, exp)
            ok = scores["hits"]
            total = scores["total"]
            score = scores["score"]
        print(f"{case:18s} {ok}/{total} ({score:.2f}) {dt:.1f}s")
        snippet = " | ".join(text.split("\n")[:3])[:120]
        print(f"    -> {snippet}")


if __name__ == "__main__":
    main()
