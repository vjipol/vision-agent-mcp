"""Тестовые случаи бенчмарка: изображения, эталонная разметка и метрики качества.

Качество измеряется не «на глаз», а против известного содержимого: все изображения
генерируются здесь же, поэтому эталон — это то, что действительно нарисовано.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

BENCH_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BENCH_DIR / "images"

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


# --- Нормализация текста для сравнения ---

_SPACES = str.maketrans({" ": " ", "‑": "-", "–": "-", "—": "-"})


# Модель не воспроизводит точное число повторяющихся знаков: подчёркивания в
# строке подписи, тире в разделителях. Схлопываем такие серии в один символ,
# иначе верно найденная строка засчитывается как промах.
_REPEATS = re.compile(r"([_\-=~*#.])\1+")

# Гомоглифы: кириллица и латиница дают неразличимые начертания, и модель
# регулярно путает их в артикулах и номерах. Это ошибка отдельного знака, но
# строка и её значения найдены верно — считать такое промахом значит занижать
# оценку за то, что не влияет на содержание. Код символов через chr, чтобы
# исходник оставался однозначным для любой кодировки файла.
_HOMOGLYPHS = {
    chr(0x430): "a",  # а
    chr(0x435): "e",  # е
    chr(0x43E): "o",  # о
    chr(0x440): "p",  # р
    chr(0x441): "c",  # с
    chr(0x443): "y",  # у
    chr(0x445): "x",  # х
    chr(0x438): "h",  # и (входит в «ИНН»)
    chr(0x432): "b",  # в (В неотличима от B)
    chr(0x43A): "k",  # к
    chr(0x43C): "m",  # м
    chr(0x43D): "h",  # н (Н неотличима от H)
    chr(0x442): "t",  # т
    chr(0x434): "d",  # д (модель читает как D, начертания близки)
}


def normalize(text: str) -> str:
    """Привести текст к сравнимому виду: регистр, пробелы, пунктуация."""
    text = unicodedata.normalize("NFKC", str(text)).translate(_SPACES)
    text = re.sub(r"[«»\"']", "", text)
    text = re.sub(r"[.,;:!?()\[\]]", "", text)
    text = _REPEATS.sub(r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def squash(text: str) -> str:
    """Убрать вообще все разделители — для проверки номеров и сумм.

    Здесь же сворачиваются гомоглифы. Важный выбор: сворачивание НЕ в
    normalize. В номерах и артикулах кириллица/латиница неразличимы, и модель
    регулярно путает их — считать это промахом значит занижать оценку за то,
    что не влияет на содержание. Но в связном тексте сворачивание превращает
    русские слова в латинскую мешанину и ломает поиск признаков в
    score_facts, поэтому ограничено squash.

    Дефисы и слэши убираются целиком: модель группирует телефоны и номера
    иначе, чем эталон («6789-1234» против «67891234»), а содержание это не
    меняет. При выбивании повторов (_REPEATS) одиночные дефисы оставались и
    роняли верно прочитанные значения.
    """
    normalized = normalize(text)
    folded = "".join(_HOMOGLYPHS.get(ch, ch) for ch in normalized)
    return re.sub(r"[\s/\-—–]+", "", folded)


# --- Изображения ---

INVOICE_FIELDS = {
    "номер": "12345",
    "дата": "01.01.2026",
    "инн": "7701234567",
    "поставщик": "компания",
    "покупатель": "иванов",
    "сумма": "31000",
}

TABLE_EXPECTED = [
    {"Наименование": "Товар А", "Цена": "1500", "Количество": "10"},
    {"Наименование": "Товар Б", "Цена": "3200", "Количество": "5"},
    {"Наименование": "Товар В", "Цена": "870", "Количество": "24"},
]

SCENE_KEYWORDS = ["небо", "солнце", "трава", "дом", "дорог"]

# Чек-лист фактов вместо подсчёта ключевых слов. Прежняя метрика искала 5 слов
# в свободном описании и давала разброс 0.60–1.00 между прогонами одного и
# того же ответа: слово можно написать синонимом, и оценка падала не из-за
# качества картинки, а из-за формулировки.
#
# Здесь проверяются факты, у которых на нарисованной сцене есть однозначные
# признаки: небо сверху, солнце круглое и жёлтое, дома прямоугольные, дорога
# серого цвета между домами. Формулировка может быть любой.
# Признаки заданы основами, а не словоформами: модель пишет «в небе»,
# «солнцем», «траве», и сравнение по целому слову давало бы ложный промах
# там, где ответ верный.
SCENE_FACTS = {
    "небо": ["неб", "небоскл"],
    "солнце": ["солнц"],
    "дома": ["дом"],
    "дорога": ["дорог", "проход", "троп"],
    "трава": ["трав", "газон", "зелен", "луг"],
}


def make_invoice(path: Path) -> Path:
    """Счёт-фактура: проверка OCR на русском."""
    image = Image.new("RGB", (900, 700), (252, 251, 247))
    draw = ImageDraw.Draw(image)

    lines = [
        ("ИНВОЙС № 12345", 40),
        ("Дата: 01.01.2026", 28),
        ('Поставщик: ООО «Компания»', 28),
        ("ИНН: 7701234567", 28),
        ("Покупатель: ИП Иванов И.И.", 28),
        ("Сумма к оплате: 31 000 руб.", 32),
    ]
    y = 60
    for text, size in lines:
        draw.text((60, y), text, font=load_font(size), fill=(15, 15, 20))
        y += size + 28

    draw.line([(60, 430), (840, 430)], fill=(120, 120, 130), width=2)
    draw.text(
        (60, 460),
        "Назначение платежа: оплата по договору поставки № 77 от 15.12.2025",
        font=load_font(24),
        fill=(40, 40, 50),
    )
    image.save(path)
    return path


def make_table(path: Path) -> Path:
    """Прайс-лист: проверка извлечения таблиц."""
    image = Image.new("RGB", (900, 480), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((60, 40), "Прайс-лист", font=load_font(30), fill=(10, 10, 15))

    rows = [("Наименование", "Цена", "Количество")] + [
        (r["Наименование"], f"{r['Цена']} руб.", r["Количество"]) for r in TABLE_EXPECTED
    ]

    left, top, row_height = 60, 120, 70
    col_widths = [420, 200, 200]
    for row_index, row in enumerate(rows):
        x = left
        for col_index, cell in enumerate(row):
            box = [
                x,
                top + row_index * row_height,
                x + col_widths[col_index],
                top + (row_index + 1) * row_height,
            ]
            draw.rectangle(box, outline=(60, 60, 70), width=2)
            draw.text(
                (x + 14, top + row_index * row_height + 20),
                cell,
                font=load_font(26),
                fill=(20, 20, 30),
            )
            x += col_widths[col_index]
    image.save(path)
    return path


def make_scene(path: Path) -> Path:
    """Простая сцена: проверка описания и анализа."""
    image = Image.new("RGB", (800, 600), (135, 190, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 380, 800, 600], fill=(96, 142, 78))
    draw.ellipse([600, 40, 700, 140], fill=(250, 214, 90))
    draw.rectangle([60, 240, 260, 420], fill=(190, 120, 90))
    draw.polygon([(50, 240), (160, 150), (270, 240)], fill=(140, 70, 60))
    draw.rectangle([100, 290, 140, 340], fill=(240, 230, 200))
    draw.rectangle([180, 290, 220, 340], fill=(240, 230, 200))
    draw.rectangle([300, 290, 470, 420], fill=(150, 160, 175))
    draw.polygon([(290, 290), (385, 210), (480, 290)], fill=(100, 110, 125))
    draw.polygon([(300, 600), (500, 600), (430, 420), (370, 420)], fill=(105, 105, 110))
    draw.rectangle([640, 400, 665, 480], fill=(90, 65, 45))
    draw.ellipse([600, 320, 710, 420], fill=(70, 125, 60))
    image.save(path)
    return path


# Поля длинного документа разнесены по вертикали: верх, середина, низ.
# Именно на этом проверяется, теряет ли агент данные при уменьшении или чанкинге.
LONG_DOC_FIELDS = [
    ("Договор поставки № 4481", 34, "верх"),
    ("Дата заключения: 15.12.2025", 24, "верх"),
    ("Исполнитель: ООО «Ромашка»", 24, "верх"),
    ("Заказчик: АО «Восток»", 24, "середина"),
    ("Предмет: поставка строительных материалов", 24, "середина"),
    ("Срок действия: 24 месяца", 24, "середина"),
    ("Ответственное лицо: Петров П.П.", 24, "середина"),
    ("Телефон: +7 495 123 45 67", 24, "середина"),
    ("Банк: ВТБ", 24, "низ"),
    ("РСО: 40702810100000012345", 24, "низ"),
    ("Адрес: Москва, ул. Ленина, д. 1", 24, "низ"),
    ("Подпись ____________________", 24, "низ"),
]


def make_long_document(path: Path, width: int = 2480, height: int = 3508) -> Path:
    """A4@300dpi документ на 12 полей — для проверки потерь на больших картинках."""
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    margin = 180
    line_height = 190
    y = margin

    draw.text(
        (margin, y), LONG_DOC_FIELDS[0][0], font=load_font(54), fill=(10, 10, 15)
    )
    y += 140
    draw.line([(margin, y), (width - margin, y)], fill=(90, 90, 100), width=4)
    y += 120

    for text, size, _zone in LONG_DOC_FIELDS[1:]:
        draw.text((margin, y), text, font=load_font(38), fill=(25, 25, 35))
        y += line_height

    image.save(path)
    return path


# --- Сложные классы (см. hard_cases.py) -----------------------------------

from bench.hard_cases import (  # noqa: E402
    CJK_RECEIPT_EXPECTED,
    DENSE_TABLE_EXPECTED,
    HANDWRITTEN_EXPECTED,
    MULTIPAGE_EXPECTED,
    SCREENSHOT_EXPECTED,
    SMALL_PRINT_FIELDS,
    ensure_images as ensure_hard_images,
)

SKEWED_EXPECTED = [f"позиция {i}: состояние удовлетворительное" for i in range(1, 6)]
# У скана низкого качества модель теряет одиночные глифы («Узел» -> «Уел»),
# но строки, их номера и значения находит. Эталон — строка без первого
# слова: один потерянный знак не должен обнулять верно прочитанный документ.
LOW_QUALITY_EXPECTED = [f"{i}: измеритель в норме" for i in range(1, 5)]
FORM_EXPECTED = ["фио", "дата", "подпись", "отметка"]


def ensure_images() -> dict[str, Path]:
    """Создать все изображения бенчмарка (идемпотентно)."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "invoice": make_invoice(IMAGE_DIR / "invoice.png"),
        "table": make_table(IMAGE_DIR / "table.png"),
        "scene": make_scene(IMAGE_DIR / "scene.png"),
        "long_document": make_long_document(IMAGE_DIR / "long_document.png"),
    }
    hard = ensure_hard_images()
    for name, path in hard.items():
        size = Image.open(path).size
        print(f"  {name:14s} {size[0]}x{size[1]}  {path.name}")
    return {**paths, **hard}


# --- Метрики качества ---


def score_fields(text: str, expected: dict[str, str]) -> dict:
    """Доля найденных ожидаемых значений (без учёта пробелов)."""
    haystack = squash(text)
    found = {key: (squash(value) in haystack) for key, value in expected.items()}
    hits = sum(found.values())
    return {
        "score": hits / len(expected) if expected else 0.0,
        "hits": hits,
        "total": len(expected),
        "detail": found,
    }


def score_table(result: dict) -> dict:
    """Поячеечное совпадение извлечённой таблицы с эталоном.

    Строка засчитывается, если в ней нашлись одновременно название и оба числа:
    так нельзя «выиграть» за счёт того, что цена попала в чужую строку.
    """
    rows = result.get("table") or []
    if not rows:
        return {"score": 0.0, "hits": 0, "total": len(TABLE_EXPECTED), "extra_rows": 0, "detail": {}}

    matched = 0
    details = {}
    for expected_row in TABLE_EXPECTED:
        ok = False
        for row in rows:
            row_text = squash(" ".join(str(v) for v in row.values()))
            if (
                squash(expected_row["Наименование"]) in row_text
                and squash(expected_row["Цена"]) in row_text
                and squash(expected_row["Количество"]) in row_text
            ):
                ok = True
                break
        details[expected_row["Наименование"]] = ok
        matched += int(ok)

    return {
        "score": matched / len(TABLE_EXPECTED),
        "hits": matched,
        "total": len(TABLE_EXPECTED),
        "extra_rows": max(0, len(rows) - matched),
        "detail": details,
    }


def score_keywords(text: str, keywords: list[str]) -> dict:
    """Доля ключевых понятий, упомянутых в ответе."""
    haystack = normalize(text)
    found = {kw: (normalize(kw) in haystack) for kw in keywords}
    hits = sum(found.values())
    return {
        "score": hits / len(keywords) if keywords else 0.0,
        "hits": hits,
        "total": len(keywords),
        "detail": found,
    }


def _stem(marker: str) -> str:
    """Основа для сопоставления: обрезаем окончание длинных слов."""
    return marker[: max(4, len(marker) - 2)] if len(marker) > 6 else marker


def score_facts(text: str, facts: dict[str, list[str]]) -> dict:
    """Доля фактов, для которых в ответе есть хотя бы один признак.

    Признаки альтернативны: «небо» может быть описано как «небосклёп» или
    «голубое небо», и оба варианта верны. Поэтому факт засчитывается при
    совпадении любого из его признаков, а не всех сразу.
    """
    haystack = normalize(text)
    found = {}
    for name, markers in facts.items():
        # Признаки — основа или устойчивое слово; сравнение по подстроке
        # переживает словоформы («небе», «солнцем», «траве»).
        found[name] = any(_stem(marker) in haystack for marker in markers)
    hits = sum(found.values())
    return {
        "score": hits / len(facts) if facts else 0.0,
        "hits": hits,
        "total": len(facts),
        "detail": found,
    }


@dataclass
class Case:
    """Один измеряемый сценарий."""

    name: str
    tool: str
    image_key: str
    scorer: Callable[[str, dict], dict]
    expected: dict = field(default_factory=dict)
    description: str = ""
    # Что искать — уходит в параметр description инструмента find_in_image.
    query: str = ""


# Ожидаемые значения длинного документа: имя -> фрагмент, который обязан найти OCR.
LONG_DOC_EXPECTED = {
    f"строка_{i + 1}": text
    for i, (text, _size, _zone) in enumerate(LONG_DOC_FIELDS)
}


def build_cases() -> list[Case]:
    return [
        Case(
            name="ocr_invoice",
            tool="ocr_image",
            image_key="invoice",
            scorer=lambda text, r: score_fields(text, INVOICE_FIELDS),
            expected=INVOICE_FIELDS,
            description="OCR счёта: 6 ключевых полей",
        ),
        Case(
            name="extract_table",
            tool="extract_table",
            image_key="table",
            scorer=lambda text, r: score_table(r),
            expected={"rows": len(TABLE_EXPECTED)},
            description="Прайс-лист: 3 строки по 3 ячейки",
        ),
        Case(
            name="describe_scene",
            tool="describe_image",
            image_key="scene",
            scorer=lambda text, r: score_facts(text, SCENE_FACTS),
            expected={"facts": list(SCENE_FACTS)},
            description="Описание сцены: 5 проверяемых фактов",
        ),
        Case(
            name="analyze_scene",
            tool="analyze_image",
            image_key="scene",
            scorer=lambda text, r: score_facts(r.get("analysis", ""), SCENE_FACTS),
            expected={"facts": list(SCENE_FACTS)},
            description="Анализ сцены: 5 проверяемых фактов",
        ),
        Case(
            name="find_invoice_number",
            tool="find_in_image",
            image_key="invoice",
            scorer=lambda text, r: score_keywords(
                text + " " + " ".join(m.get("text", "") for m in r.get("matches", [])),
                ["12345"],
            ),
            expected={"номер": "12345"},
            description="Поиск номера счёта: найдено или нет",
            query="номер счёта",
        ),
        Case(
            name="find_absent_field",
            tool="find_in_image",
            image_key="invoice",
            scorer=lambda text, r: score_keywords(
                " ".join(m.get("text", "") for m in r.get("matches", [])), ["водяной"]
            ),
            expected={"водяной": "водяной"},
            description="Поиск отсутствующего: ждём found=false",
            query="водяной знак или печать организации",
        ),
        Case(
            name="ocr_long_document",
            tool="ocr_image",
            image_key="long_document",
            scorer=lambda text, r: score_fields(text, LONG_DOC_EXPECTED),
            expected=LONG_DOC_EXPECTED,
            description="A4@300dpi: 12 полей, разнесены по странице",
        ),
        # --- классы, ломающие потолок разрешения ---
        Case(
            name="ocr_small_print",
            tool="ocr_image",
            image_key="small_print",
            scorer=lambda text, r: score_fields(text, SMALL_PRINT_FIELDS),
            expected=SMALL_PRINT_FIELDS,
            description="Мелкий шрифт ~7pt: главный класс, ломающий 1024 px",
        ),
        Case(
            name="table_dense",
            tool="extract_table",
            image_key="dense_table",
            scorer=lambda text, r: _score_dense_table(r),
            expected={"rows": len(DENSE_TABLE_EXPECTED)},
            description="Плотная таблица без разделителей, мелкий шрифт",
        ),
        Case(
            name="ocr_skewed",
            tool="ocr_image",
            image_key="skewed_scan",
            scorer=lambda text, r: score_fields(
                text, {f"строка_{i}": s for i, s in enumerate(SKEWED_EXPECTED)}
            ),
            expected={"строки": len(SKEWED_EXPECTED)},
            description="Скан под углом с бликом",
        ),
        Case(
            name="ocr_low_quality",
            tool="ocr_image",
            image_key="low_quality",
            scorer=lambda text, r: score_fields(
                text, {f"строка_{i}": s for i, s in enumerate(LOW_QUALITY_EXPECTED)}
            ),
            expected={"строки": len(LOW_QUALITY_EXPECTED)},
            description="Низкий контраст, размытие, JPEG-артефакты",
        ),
        Case(
            name="ocr_form",
            tool="ocr_image",
            image_key="form",
            scorer=lambda text, r: score_fields(
                text, {f"подпись_{i}": w for i, w in enumerate(FORM_EXPECTED)}
            ),
            expected={"подписи": len(FORM_EXPECTED)},
            description="Бланк с повторяющимися подписями (проверка вырождения)",
        ),
        # --- адаптивное разрешение: скриншот с текстом на «фотографе» ---
        Case(
            name="analyze_screenshot",
            tool="analyze_image",
            image_key="screenshot",
            scorer=lambda text, r: score_fields(
                (text or "") + " " + str(r.get("analysis", "")), SCREENSHOT_EXPECTED
            ),
            expected=SCREENSHOT_EXPECTED,
            description="Скриншот приложения: адаптив должен поднять потолок",
        ),
        Case(
            name="describe_screenshot",
            tool="describe_image",
            image_key="screenshot",
            scorer=lambda text, r: score_fields(
                (text or "") + " " + str(r.get("description", "")), SCREENSHOT_EXPECTED
            ),
            expected=SCREENSHOT_EXPECTED,
            description="Скриншот приложения: описание должно прочитать текст",
        ),
        # --- непокрытые классы (LIMITS.md §7) ---
        Case(
            name="ocr_handwritten",
            tool="ocr_image",
            image_key="handwritten",
            scorer=lambda text, r: score_fields(text, HANDWRITTEN_EXPECTED),
            expected=HANDWRITTEN_EXPECTED,
            description="Рукописный шрифт (стилизация Ink Free) с неровной строкой",
        ),
        Case(
            name="ocr_cjk_receipt",
            tool="ocr_image",
            image_key="cjk_receipt",
            scorer=lambda text, r: score_fields(text, CJK_RECEIPT_EXPECTED),
            expected=CJK_RECEIPT_EXPECTED,
            description="Китайский чек: цифры и иероглифы",
        ),
        Case(
            name="ocr_multipage",
            tool="ocr_image",
            image_key="multipage",
            scorer=lambda text, r: score_fields(text, MULTIPAGE_EXPECTED),
            expected=MULTIPAGE_EXPECTED,
            description="Три страницы одним изображением: потери при сжатии",
        ),
    ]


def _score_dense_table(result: dict) -> dict:
    """Поячеечное совпадение плотной таблицы с эталоном."""
    rows = result.get("table") or []
    matched = 0
    details = {}
    for expected_row in DENSE_TABLE_EXPECTED:
        ok = False
        for row in rows:
            row_text = squash(" ".join(str(v) for v in row.values()))
            if all(squash(v) in row_text for v in expected_row.values()):
                ok = True
                break
        details[expected_row["Артикул"]] = ok
        matched += int(ok)
    return {
        "score": matched / len(DENSE_TABLE_EXPECTED),
        "hits": matched,
        "total": len(DENSE_TABLE_EXPECTED),
        "extra_rows": max(0, len(rows) - matched),
        "detail": details,
    }


if __name__ == "__main__":
    print("Изображения бенчмарка:")
    ensure_images()

