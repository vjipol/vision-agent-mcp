"""CLI бенчмарка: запуск этапов и печать сводки.

Примеры:
    python -X utf8 bench\\run.py --stage resolution
    python -X utf8 bench\\run.py --stage context --repeats 2
    python -X utf8 bench\\run.py --list
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bench import cases as cases_module  # noqa: E402
from bench.runner import (  # noqa: E402
    RESULTS_DIR,
    Variant,
    run_variant,
    save,
)


def _cases(names: list[str] | None):
    all_cases = cases_module.build_cases()
    if not names:
        return all_cases
    wanted = set(names)
    selected = [c for c in all_cases if c.name in wanted]
    if not selected:
        raise SystemExit(f"Нет таких случаёв: {names}. Есть: {[c.name for c in all_cases]}")
    return selected


def stage_resolution() -> list[Variant]:
    """Разрешение входного изображения: главный рычаг скорости и качества."""
    return [
        Variant(name=f"res_{d}", env={"VAM_MAX_DIMENSION": str(d)})
        for d in (512, 768, 1024, 1536, 2048)
    ]


def stage_context() -> list[Variant]:
    """Размер контекстного окна: влияет на VRAM и скорость предпросмотра."""
    return [
        Variant(
            name=f"ctx_{c}",
            launch_overrides={"ctx": c},
            note=f"--ctx-size {c}",
        )
        for c in (2048, 4096, 8192, 16384)
    ]


def stage_reasoning() -> list[Variant]:
    """Режимы мышления: выключено, уровень усилий, жёсткий бюджет, свободно."""
    return [
        Variant(
            name="think_off",
            launch_args=["--reasoning", "off"],
            note="размышления отключены",
        ),
        Variant(
            name="effort_minimal",
            launch_args=["--reasoning", "on", "--reasoning-effort", "minimal"],
            note="--reasoning-effort minimal",
        ),
        Variant(
            name="effort_low",
            launch_args=["--reasoning", "on", "--reasoning-effort", "low"],
            note="--reasoning-effort low",
        ),
        Variant(
            name="effort_medium",
            launch_args=["--reasoning", "on", "--reasoning-effort", "medium"],
            note="--reasoning-effort medium",
        ),
        Variant(
            name="effort_high",
            launch_args=["--reasoning", "on", "--reasoning-effort", "high"],
            note="--reasoning-effort high",
        ),
        Variant(
            name="budget_1024",
            launch_args=["--reasoning", "on", "--reasoning-budget", "1024"],
            note="жёсткий бюджет 1024 токена",
        ),
        Variant(
            name="think_free",
            launch_args=["--reasoning", "on"],
            note="размышления без ограничения",
        ),
    ]


def stage_reasoning_budget() -> list[Variant]:
    """Бюджет размышлений: единственный рычаг, который реально ограничивает мышление.

    `--reasoning-effort` у этой модели не помогает — наоборот, значения low и
    minimal уводят генерацию в бесконечное размышление (см. probe_reasoning.py).
    """
    return [
        Variant(
            name=f"budget_{b}",
            launch_args=["--reasoning", "on", "--reasoning-budget", str(b)],
            note=f"бюджет размышлений {b} токенов",
        )
        for b in (0, 256, 512, 1024, 2048)
    ]


def stage_chunking() -> list[Variant]:
    """Чанкинг больших документов против цельного уменьшения.

    Первая группа режет A4@300dpi на плитки и отправляет их одним запросом,
    вторая — уменьшает целиком. Точность сопоставима только если понятно,
    какой ценой даётся каждая из них.
    """
    return [
        Variant(
            name="whole_1024",
            env={"VAM_MAX_DIMENSION": "1024", "VAM_CHUNK_MIN_DIMENSION": "0"},
            note="целиком, потолок 1024px",
        ),
        Variant(
            name="whole_2048",
            env={"VAM_MAX_DIMENSION": "2048", "VAM_CHUNK_MIN_DIMENSION": "0"},
            note="целиком, потолок 2048px",
        ),
        Variant(
            name="chunk_2x2",
            env={"VAM_MAX_DIMENSION": "1024", "VAM_CHUNK_MIN_DIMENSION": "1800"},
            note="плитки 2x2 по 1024px",
        ),
        Variant(
            name="chunk_2x3",
            env={"VAM_MAX_DIMENSION": "1024", "VAM_CHUNK_MIN_DIMENSION": "2400"},
            note="плитки по узкой стороне (2x3)",
        ),
        Variant(
            name="chunk_3x4",
            env={"VAM_MAX_DIMENSION": "1024", "VAM_CHUNK_MIN_DIMENSION": "4000"},
            note="плитки 3x4 по 1024px",
        ),
    ]


HARD_CASES = ["ocr_small_print", "table_dense", "ocr_skewed", "ocr_low_quality", "ocr_form"]


def stage_resolution_hard() -> list[Variant]:
    """Потолок разрешения на классах, которые его ломают.

    Главный замер для обоснования дефолта: чистые картинки дают 1.00 уже на
    1024 px, поэтому оптимум на них не виден.
    """
    return [
        Variant(
            name=f"hard_{d}",
            env={"VAM_MAX_DIMENSION": str(d)},
            note=f"потолок {d} px для всех инструментов",
        )
        for d in (1024, 1536, 2048)
    ]


def stage_chunking_hard() -> list[Variant]:
    """Даёт ли нарезка выигрыш там, где детализации не хватает."""
    return [
        Variant(
            name="hard_whole_1024",
            env={"VAM_MAX_DIMENSION": "1024", "VAM_CHUNK_MIN_DIMENSION": "0"},
            note="целиком 1024 px",
        ),
        Variant(
            name="hard_whole_1536",
            env={"VAM_MAX_DIMENSION": "1536", "VAM_CHUNK_MIN_DIMENSION": "0"},
            note="целиком 1536 px",
        ),
        Variant(
            name="hard_chunk_2x2",
            env={"VAM_MAX_DIMENSION": "1536", "VAM_CHUNK_MIN_DIMENSION": "1800",
                 "VAM_CHUNK_MAX_GRID": "2", "VAM_CHUNK_TILE_DIMENSION": "2048"},
            note="плитки 2x2, потолок плитки 2048",
        ),
        Variant(
            name="hard_chunk_3x3",
            env={"VAM_MAX_DIMENSION": "1280", "VAM_CHUNK_MIN_DIMENSION": "1800",
                 "VAM_CHUNK_MAX_GRID": "3", "VAM_CHUNK_TILE_DIMENSION": "1408"},
            note="плитки 3x3, потолок плитки 1408",
        ),
    ]


def stage_preprocessing() -> list[Variant]:
    """Позволяет ли предобработка обойтись меньшим разрешением.

    Ключевой вопрос: если контраст и резкость дают качество 2048 px на
    разрешении 1024 px, время запроса падает в семь раз.
    """
    return [
        Variant(
            name="raw_2048",
            env={"VAM_MAX_DIMENSION": "2048"},
            note="без предобработки, 2048 px (эталон качества)",
        ),
        Variant(
            name="prep_1024",
            env={"VAM_MAX_DIMENSION": "1024", "VAM_PREPROCESSING_ENABLED": "1"},
            note="предобработка, 1024 px",
        ),
        Variant(
            name="prep_1536",
            env={"VAM_MAX_DIMENSION": "1536", "VAM_PREPROCESSING_ENABLED": "1"},
            note="предобработка, 1536 px",
        ),
        Variant(
            name="raw_1024",
            env={"VAM_MAX_DIMENSION": "1024"},
            note="без предобработки, 1024 px (контроль)",
        ),
    ]


def stage_reasoning_budget_hard() -> list[Variant]:
    """Перенастройка бюджета мышления на сложном корпусе.

    Значение 256 подобрано на четырёх простых задачах — OCR счёта, таблица,
    описание и анализ сцены. Сложные классы требуют больше рассуждений:
    плотная таблица и мелкий шрифт это проверяют.
    """
    return [
        Variant(
            name=f"hardbudget_{b}",
            launch_args=["--reasoning", "on", "--reasoning-budget", str(b)],
            note=f"бюджет размышлений {b} токенов",
        )
        for b in (128, 256, 512, 1024)
    ]


def stage_vision_tokens() -> list[Variant]:
    """Прямое управление числом vision-токенов вместо разрешения.

    `--image-min-tokens` / `--image-max-tokens` ограничивают токены каждой
    картинки, а не пиксели. Это более точная ручка: у широкой картинки и у
    высокой одинаковый бюджет токенов, тогда как ограничение по пикселям даёт
    им разное качество. Плюс ограничение по токенам совпадает с реальной ценой
    запроса — она известна заранее.
    """
    variants = [
        Variant(
            name="tok_default",
            env={"VAM_MAX_DIMENSION": "2048"},
            note="без ограничения токенов (эталон)",
        )
    ]
    for limit in (1024, 1536, 2048):
        variants.append(
            Variant(
                name=f"tok_max{limit}",
                launch_args=["--image-max-tokens", str(limit)],
                note=f"не более {limit} vision-токенов на картинку",
            )
        )
    return variants


def stage_sampling() -> list[Variant]:
    """Параметры сэмплирования: влияют на стабильность структурного вывода."""
    return [
        Variant(name=f"temp_{t}", env={"VAM_TEMPERATURE": str(t)})
        for t in (0.0, 0.1, 0.3, 0.6)
    ] + [
        Variant(name="rp_1.0", env={"VAM_REPEAT_PENALTY": "1.0"}),
        Variant(name="rp_1.3", env={"VAM_REPEAT_PENALTY": "1.3"}),
    ]


def stage_kv_cache() -> list[Variant]:
    """Типы KV-кэша: компромисс между памятью и качеством."""
    def variant(name: str, k: str, v: str) -> Variant:
        return Variant(
            name=name,
            launch_overrides={
                "extra_args": _without_cache_args() + ["-ctk", k, "-ctv", v]
            },
            note=f"K={k} V={v}",
        )

    return [
        variant("kv_f16_f16", "f16", "f16"),
        variant("kv_q8_q8", "q8_0", "q8_0"),
        variant("kv_q8_q4", "q8_0", "q4_0"),
        variant("kv_q4_q4", "q4_0", "q4_0"),
    ]


def _without_cache_args() -> list:
    from vision_agent.config import get_config

    args = list(get_config()["server_launch"].get("extra_args", []))
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg in ("-ctk", "-ctv"):
            skip = True
            continue
        out.append(arg)
    return out


def stage_adaptive() -> list[Variant]:
    """Адаптивное разрешение против фиксированных потолков.

    Вопрос замера: теряет ли «фотографический» 1024 px текст на скриншотах и
    что стоит перевод фото-инструментов на 1536 px. Режим auto (детектор
    сильных граней) идёт третьим вариантом — его решение видно в
    resolution_mode/detail_density результата.
    """
    return [
        Variant(
            name="fixed_1024",
            env={"VAM_MAX_DIMENSION_BY_TOOL": "analyze_image=1024,describe_image=1024"},
            note="фиксированный 1024 px для обоих инструментов",
        ),
        Variant(
            name="fixed_1536",
            env={"VAM_MAX_DIMENSION_BY_TOOL": "analyze_image=1536,describe_image=1536"},
            note="фиксированный 1536 px для обоих инструментов",
        ),
        Variant(
            name="auto",
            env={
                "VAM_MAX_DIMENSION_BY_TOOL": "analyze_image=auto,describe_image=auto",
                "VAM_ADAPTIVE": "1",
            },
            note="адаптивный выбор по доле сильных граней",
        ),
    ]


def stage_coverage() -> list[Variant]:
    """Классы, помеченные в LIMITS.md как неизмеренные.

    Рукопись, китайский чек и многостраничность. Второй вариант показывает
    единственную меру против потерь на многостраничности: нарезку плитками
    с поднятой памятью контекста. Таймаут и ретраи у чанкинга обрезаны:
    длинный промпт (пара плиток по ~1500 vision-токенов) роняет decode до
    ~3.4 т/с, и три ретрая по 900 с ничего не добавляют.
    """
    return [
        Variant(name="default", env={}, note="текущие дефолты"),
        Variant(
            name="chunked_ctx16k",
            env={
                "VAM_CHUNK_MIN_DIMENSION": "1800",
                "VAM_REQUEST_TIMEOUT_SEC": "240",
                "VAM_MAX_RETRIES": "0",
            },
            launch_overrides={"ctx": 16384},
            note="чанкинг включён, контекст 16384, без ретраев",
        ),
    ]


STAGES = {
    "resolution": (stage_resolution, ["ocr_invoice", "extract_table", "ocr_long_document"]),
    "context": (stage_context, ["ocr_invoice", "ocr_long_document"]),
    "reasoning": (stage_reasoning, ["ocr_invoice", "analyze_scene", "extract_table"]),
    "reasoning_budget": (
        stage_reasoning_budget,
        ["ocr_invoice", "analyze_scene", "extract_table", "ocr_long_document"],
    ),
    "sampling": (stage_sampling, ["ocr_invoice", "extract_table"]),
    "kv_cache": (stage_kv_cache, ["ocr_invoice", "analyze_scene"]),
    "chunking": (stage_chunking, ["ocr_long_document"]),
    "resolution_hard": (stage_resolution_hard, HARD_CASES + ["ocr_invoice"]),
    "reasoning_budget_hard": (
        stage_reasoning_budget_hard,
        ["ocr_small_print", "table_dense", "ocr_low_quality", "ocr_invoice"],
    ),
    "vision_tokens": (
        stage_vision_tokens,
        ["ocr_small_print", "table_dense", "ocr_invoice", "describe_scene"],
    ),
    "preprocessing": (
        stage_preprocessing,
        ["ocr_small_print", "table_dense", "ocr_low_quality", "ocr_skewed", "ocr_invoice"],
    ),
    "chunking_hard": (stage_chunking_hard, HARD_CASES),
    "adaptive": (
        stage_adaptive,
        ["describe_scene", "analyze_scene", "describe_screenshot", "analyze_screenshot"],
    ),
    "coverage": (
        stage_coverage,
        ["ocr_handwritten", "ocr_cjk_receipt", "ocr_multipage"],
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Бенчмарк vision-agent")
    parser.add_argument("--stage", help="этап: " + ", ".join(STAGES))
    parser.add_argument("--cases", nargs="*", help="ограничить набор случаёв")
    parser.add_argument("--repeats", type=int, default=1, help="повторов на вариант")
    parser.add_argument("--list", action="store_true", help="показать этапы и выйти")
    args = parser.parse_args()

    if args.list or not args.stage:
        print("Этапы:")
        for name, (builder, case_names) in STAGES.items():
            variants = len(builder()) if builder else 0
            print(f"  {name:12s} вариантов: {variants or '?'}  случаи: {', '.join(case_names)}")
        return 0

    if args.stage not in STAGES:
        raise SystemExit(f"Неизвестный этап: {args.stage}")

    selected = _cases(args.cases or STAGES[args.stage][1])
    builder = STAGES[args.stage][0]
    if builder is None:
        raise SystemExit(f"Этап {args.stage} запускается отдельным скриптом")
    variants = builder()

    print("Изображения:")
    images = cases_module.ensure_images()
    print(f"\nЭтап: {args.stage} | вариантов: {len(variants)} | случаёв: {len(selected)}\n")

    results_file = RESULTS_DIR / f"{args.stage}.jsonl"
    all_measurements = []

    for index, variant in enumerate(variants, 1):
        print(f"[{index}/{len(variants)}] {variant.name}"
              + (f"  ({variant.note})" if variant.note else ""), flush=True)
        measurements = run_variant(
            variant, selected, images,
            state_dir=RESULTS_DIR / "state" / f"{args.stage}-{variant.name}",
            repeats=args.repeats,
        )
        save(measurements, results_file)
        all_measurements.extend(measurements)

    print(f"\nГотово. Результаты: {results_file}")
    from bench.report import render_file

    print()
    render_file(results_file)
    return 0


if __name__ == "__main__":
    started = time.time()