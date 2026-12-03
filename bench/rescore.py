"""Пересчёт оценок без повторного обращения к модели.

Ответы лежат в кэше состояния каждого варианта, поэтому после исправления
метрики качества результаты можно переоценить бесплатно — без часов GPU-времени.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bench import cases as cases_module  # noqa: E402
from bench.runner import RESULTS_DIR  # noqa: E402


def _find_answer(cache_dir: Path, case) -> dict | None:
    """Найти в кэше ответ именно этого случая.

    В каталоге лежат записи всех инструментов варианта, поэтому выбираем по
    совпадению image_path и формы результата.
    """
    if not cache_dir.exists():
        return None

    # Сопоставление случаю: файлы различаются по имени, а не по ключу кэша.
    wanted = {
        "ocr_invoice": "invoice.png",
        "extract_table": "table.png",
        "table_dense": "dense_table.png",
        "describe_scene": "scene.png",
        "analyze_scene": "scene.png",
        "ocr_long_document": "long_document.png",
        "ocr_small_print": "small_print.png",
        "ocr_skewed": "skewed_scan.png",
        "ocr_low_quality": "low_quality.png",
        "ocr_form": "form.png",
        "multipage": "multipage.png",
        "ocr_multipage": "multipage.png",
        "describe_screenshot": "screenshot.png",
        "analyze_screenshot": "screenshot.png",
        "ocr_handwritten": "handwritten.png",
        "ocr_cjk_receipt": "cjk_receipt.png",
    }[case.name]

    for path in cache_dir.glob("*.json"):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not result.get("image_path", "").endswith(wanted):
            continue
        # analyze и describe работают с одним файлом — различает формат ответа.
        if case.tool == "extract_table" and "table" not in result:
            continue
        if case.tool in ("ocr_invoice", "ocr_long_document") and "text" not in result:
            continue
        if case.tool == "analyze_scene" and "analysis" not in result:
            continue
        if case.tool == "describe_scene" and "description" not in result:
            continue
        return result
    return None


def rescore_stage(stage: str) -> int:
    """Пересчитать stage-файл, опираясь на кэш ответов вариантов."""
    cases = {c.name: c for c in cases_module.build_cases()}
    state_root = RESULTS_DIR / "state"
    rows = []

    for line in (RESULTS_DIR / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        case = cases.get(row["case"])
        if case is None:
            continue

        cache_dir = state_root / f"{stage}-{row['variant']}" / "cache"
        answer = _find_answer(cache_dir, case)
        if answer is None:
            rows.append(row)
            continue

        scored = case.scorer(answer.get("content", ""), answer)
        row["score"] = scored["score"]
        row["hits"] = scored["hits"]
        row["detail"] = scored.get("detail", {})
        rows.append(row)

    out = RESULTS_DIR / f"{stage}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


    from bench.report import render_file

    for stage in stages:
        path = RESULTS_DIR / f"{stage}.jsonl"
        if path.exists():
            print()
            print(render_file(path, stage))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())