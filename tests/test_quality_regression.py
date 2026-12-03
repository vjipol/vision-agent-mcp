"""Регрессия качества вывода на настоящей модели.

Остальные тесты проверяют протокол и пайплайн на заглушке, которая отвечает
заранее заданным текстом. Поэтому правка промпта или смена модели проходили
незамеченными, хотя ломали ровно то, что интересует пользователя — качество
ответов.

Здесь пороги заданы явно: падение точности ниже них — это регрессия, а не
особенность корпуса. Тест требует GPU и включается флагом:

    VAM_RUN_QUALITY=1 python -X utf8 -m pytest tests\\test_quality_regression.py -v -s

Эталон записывается автоматически при первом прогоне. Перезаписать его текущими
значениями — осознанное решение, а не забывчивость:

    VAM_RUN_QUALITY=1 VAM_RECORD_QUALITY=1 python -X utf8 -m pytest tests\\test_quality_regression.py
"""

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bench import cases as cases_module  # noqa: E402
from bench.runner import RESULTS_DIR  # noqa: E402
from vision_agent import orchestrator  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("VAM_RUN_QUALITY") != "1",
    reason="Требуется реальная модель: установите VAM_RUN_QUALITY=1",
)

BASELINE_PATH = RESULTS_DIR / "quality_baseline.json"

# Порог по точности для каждого класса. Значения ниже означают регрессию
# качества, а не «сложный документ»: на момент замера класс читался уверенно.
THRESHOLDS = {
    "ocr_invoice": 1.0,
    "extract_table": 1.0,
    "ocr_long_document": 0.9,
    "ocr_skewed": 1.0,
    "ocr_form": 0.9,
    "ocr_small_print": 0.9,
    "table_dense": 0.9,
    "describe_scene": 0.8,
    "analyze_scene": 0.8,
    "ocr_low_quality": 0.9,
    # Непокрытые классы (замер coverage): цифры у рукописи стабильны,
    # буквы модель не читает; у мультистраницы мелкий заголовок 8px
    # теряется при уменьшении; китайский чек читается целиком.
    "ocr_handwritten": 0.4,
    "ocr_multipage": 0.6,
    "ocr_cjk_receipt": 0.8,
}


@pytest.fixture(scope="module")
def images():
    return cases_module.ensure_images()


@pytest.fixture(scope="module", autouse=True)
def _server():
    """Поднять модель один раз на весь модуль."""
    from vision_agent.model_server import ensure_server

    ensure_server()


def _score(case, result):
    return case.scorer(result.get("content", ""), result)


def _reasoning_budget(cfg: dict):
    args = cfg["server_launch"].get("extra_args", [])
    for index, arg in enumerate(args):
        if arg == "--reasoning-budget" and index + 1 < len(args):
            return args[index + 1]
    return None


@pytest.mark.parametrize("case_name", sorted(THRESHOLDS))
def test_quality_above_threshold(case_name, images):
    cases = {c.name: c for c in cases_module.build_cases()}
    case = cases[case_name]

    result = orchestrator.process_image(
        str(images[case.image_key]), case.tool, description=case.query
    )
    scored = _score(case, result)
    threshold = THRESHOLDS[case_name]

    print(
        "\n{}: точн={:.2f} (порог {:.2f}) время={:.1f}с conf={}/{}".format(
            case_name,
            scored["score"],
            threshold,
            result["wall_time_sec"],
            result.get("confidence"),
            result.get("confidence_source"),
        )
    )
    missed = [key for key, ok in scored.get("detail", {}).items() if not ok]
    if missed:
        print("   не найдено: {}".format(missed))

    assert scored["score"] >= threshold, (
        "{}: точность {:.2f} ниже порога {:.2f}".format(case_name, scored["score"], threshold)
    )


def test_structured_text_not_flagged_as_degenerate():
    """Бланк с одинаковыми подписями обязан читаться без ретраев."""
    from vision_agent.orchestrator import looks_structured, measure_consecutive_repetition

    form = "\n".join(
        "{}: ______________________".format(label)
        for _ in range(4)
        for label in ("ФИО", "Дата", "Подпись")
    )

    assert looks_structured(form) is True
    assert measure_consecutive_repetition(form) == 0.0


def test_recorded_quality_or_write_baseline(images):
    """Сравнение с эталоном; при его отсутствии — запись.

    Без записи тест пропускался всегда, то есть регрессия качества не ловилась
    вообще.
    """
    import json
    import platform
    import time

    from vision_agent.config import get_config

    recording = os.environ.get("VAM_RECORD_QUALITY") == "1"
    exists = BASELINE_PATH.exists()
    recorded = (
        json.loads(BASELINE_PATH.read_text(encoding="utf-8")).get("scores", {}) if exists else {}
    )

    cases = {c.name: c for c in cases_module.build_cases()}
    targets = sorted(THRESHOLDS) if (recording or not exists) else sorted(recorded)

    scores = {}
    regressions = []

    for name in targets:
        case = cases.get(name)
        # Ключ картинки — case.image_key, а не имя случая: имена не обязаны
        # совпадать (extract_table читает table.png). Прежняя проверка
        # сравнивала имя случая с ключами картинок и молча пропускала все
        # случаи — эталон не записывался, а тест «проходил» пустым.
        if case is None or case.image_key not in images:
            continue
        result = orchestrator.process_image(
            str(images[case.image_key]), case.tool, description=case.query
        )
        scored = _score(case, result)
        scores[name] = round(scored["score"], 4)
        print("\n{}: точн={:.2f} время={:.1f}с".format(name, scored["score"], result["wall_time_sec"]))

        expected = recorded.get(name)
        if not recording and exists and expected is not None:
            if scored["score"] < expected - 0.01:
                regressions.append(
                    "{}: было {:.2f}, стало {:.2f}".format(name, expected, scored["score"])
                )

    if (recording or not exists) and scores:
        cfg = get_config()
        payload = {
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": platform.platform(),
            "max_dimension": cfg.get("max_dimension"),
            "by_tool": cfg.get("max_dimension_by_tool"),
            "preprocessing": (cfg.get("preprocessing") or {}).get("enabled"),
            "reasoning_budget": _reasoning_budget(cfg),
            "scores": scores,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nЭталон записан: {}".format(BASELINE_PATH))
        return

    assert not regressions, "Регрессия качества:\n" + "\n".join(regressions)

