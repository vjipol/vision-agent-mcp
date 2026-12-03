"""Сложные классы изображений: то, на чём дефолты ломаются.

Четыре чистые картинки из исходного корпуса слишком однородны: на них 1024 px
хватает, поэтому они не могут обосновать значение потолка разрешения. Здесь
классы, которые ломают его по-настоящему:

  * мелкий шрифт — требует больше пикселей, чем A4 обычным текстом;
  * скан с наклоном и бликом;
  * фото с падением контраста и размытием;
  * плотная таблица без разделителей;
  * бланок с повторяющимися подписями (проверка защиты от вырождения).

Каждый класс знает свой эталон, поэтому точность считается, а не оценивается.
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]

# Шрифты рукописного стиля, входящие в поставку Windows. Это именно стилизация:
# Ink Free и Segoe Script имитируют письмо от руки, но не являются сканами
# настоящей рукописи — метрика класса честно называется «рукописный шрифт».
HANDWRITING_CANDIDATES = [
    r"C:\Windows\Fonts\Inkfree.ttf",
    r"C:\Windows\Fonts\segoesc.ttf",
]

# CJK-шрифты Windows. PIL не умеет шейпинг (лигатуры, арабское соединение),
# поэтому выбраны письменности, где посимвольное начертание корректно:
# китайские иероглифы и корейский не требуют контекстных форм.
CJK_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\malgun.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def load_handwriting_font(size: int) -> ImageFont.FreeTypeFont:
    for path in HANDWRITING_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return load_font(size)


def load_cjk_font(size: int) -> ImageFont.FreeTypeFont:
    for path in CJK_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=0)
    return load_font(size)


# --- эталонные данные ------------------------------------------------------

SMALL_PRINT_FIELDS = {
    "номер_договора": "77-А/19",
    "дата_подписания": "03.04.2026",
    "поставщик": "Восток",
    "получатель": "Север",
    "сумма": "1489200",
    "срок_поставки": "45",
    "склад": "Тверь",
    "менеджер": "Соколова",
    "телефон": "901",
    "условия": " prepayment не применяется".replace(" prepayment не применяется", "без предоплаты"),
}

DENSE_TABLE_EXPECTED = [
    {"Артикул": "А-001", "Цена": "1200", "Остаток": "17"},
    {"Артикул": "Б-014", "Цена": "45500", "Остаток": "3"},
    {"Артикул": "В-102", "Цена": "799", "Остаток": "148"},
    {"Артикул": "Г-233", "Цена": "23600", "Остаток": "9"},
    {"Артикул": "Д-041", "Цена": "3180", "Остаток": "62"},
]

# Подписи полей бланка: повторяются намеренно, это законная структура.
FORM_LABELS = ["ФИО", "Дата", "Подпись", "Отметка"]


def make_small_print(path: Path, width: int = 2480, height: int = 3508) -> Path:
    """A4 с мелким шрифтом: главный класс, ломающий потолок 1024 px."""
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    # Шрифт 22px на A4@300dpi — это примерно 6–7 pt, предел читаемости.
    font = load_font(22)
    draw.text((150, 100), "СЛУЖЕБНАЯ ЗАПИСКА", font=load_font(30), fill=(0, 0, 0))

    y = 220
    pairs = list(SMALL_PRINT_FIELDS.items())
    for key, value in pairs:
        draw.text((150, y), f"{key.replace('_', ' ').capitalize()}:", font=font, fill=(40, 40, 40))
        draw.text((760, y), value, font=font, fill=(0, 0, 0))
        y += 120
        draw.line([(150, y - 30), (width - 150, y - 30)], fill=(190, 190, 190), width=1)

    y += 80
    for i in range(12):
        draw.text(
            (150, y),
            f"Пункт {i + 1}. Поставка осуществляется в течение срока, указанного в договоре.",
            font=font,
            fill=(60, 60, 60),
        )
        y += 90

    image.save(path)
    return path


def make_dense_table(path: Path, width: int = 2480, height: int = 3508) -> Path:
    """Плотная таблица без визуальных разделителей."""
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = load_font(28)
    draw.text((150, 100), "ОСТАТКИ ТОВАРОВ", font=load_font(34), fill=(0, 0, 0))

    columns = [(150, 750), (900, 500), (1400, 500)]
    headers = ["Артикул", "Цена", "Остаток"]
    y = 260
    for header, (x0, span) in zip(headers, columns):
        draw.text((x0, y), header, font=load_font(30), fill=(0, 0, 0))
    y += 90

    for row in DENSE_TABLE_EXPECTED:
        for value, (x0, _span) in zip(row.values(), columns):
            draw.text((x0, y), value, font=font, fill=(30, 30, 30))
        y += 110

    image.save(path)
    return path


def make_form(path: Path, width: int = 1700, height: int = 2200) -> Path:
    """Бланк с одинаковыми подписями — проверка ложных срабатываний защиты."""
    image = Image.new("RGB", (width, height), (250, 250, 252))
    draw = ImageDraw.Draw(image)
    font = load_font(34)
    draw.text((140, 100), "АКТ ПРИЁМА-ПЕРЕДАЧИ", font=load_font(40), fill=(0, 0, 0))

    y = 260
    for block in range(4):
        for label in FORM_LABELS:
            draw.text((140, y), f"{label}: ______________________________", font=font, fill=(30, 30, 30))
            y += 110
        y += 40

    image.save(path)
    return path


def make_skewed_scan(path: Path, width: int = 2480, height: int = 3508) -> Path:
    """Скан под углом с бликом: геометрия плюс локальная засветка."""
    base = Image.new("RGB", (width, height), (250, 249, 245))
    draw = ImageDraw.Draw(base)
    font = load_font(30)

    draw.text((200, 200), "АКТ ОСМОТРА", font=load_font(44), fill=(0, 0, 0))
    y = 380
    for i in range(14):
        draw.text(
            (200, y),
            f"Позиция {i + 1}: состояние удовлетворительное, замечаний нет.",
            font=font,
            fill=(40, 40, 40),
        )
        y += 120

    # Поворот на 3.5 градуса — типичная геометрия сканера.
    rotated = base.rotate(-3.5, resample=Image.BICUBIC, expand=False, fillcolor=(250, 249, 245))

    # Блик от вспышки: осветляет часть страницы.
    overlay = Image.new("RGB", rotated.size, (0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.polygon([(0, 0), (1100, 0), (300, 3508), (0, 3508)], fill=(150, 150, 150))
    overlay = overlay.filter(ImageFilter.GaussianBlur(220))
    brightened = Image.blend(rotated, Image.new("RGB", rotated.size, (255, 255, 255)), 0.16)
    final = Image.blend(rotated, brightened, 1.0)
    final = Image.composite(final, rotated, overlay.convert("L"))

    final.save(path)
    return path


def make_low_quality(path: Path, width: int = 2480, height: int = 3508) -> Path:
    """Низкий контраст, размытие в движении, JPEG-артефакты."""
    base = Image.new("RGB", (width, height), (150, 150, 148))
    draw = ImageDraw.Draw(base)
    font = load_font(30)

    draw.text((200, 200), "ПРОТОКОЛ ОСМОТРА", font=load_font(40), fill=(90, 90, 92))
    y = 360
    for i in range(12):
        draw.text(
            (200, y),
            f"Узел {i + 1}: измеритель в норме, отклонение не выявлено.",
            font=font,
            fill=(105, 105, 108),
        )
        y += 120

    blurred = base.filter(ImageFilter.GaussianBlur(1.6))
    # Низкий контраст: сдвигаем к серому.
    gray = Image.new("RGB", base.size, (128, 128, 128))
    low_contrast = Image.blend(blurred, gray, 0.42)

    tmp = path.with_suffix(".tmp.png")
    low_contrast.save(tmp, quality=32)
    degraded = Image.open(tmp).convert("RGB")
    tmp.unlink()
    degraded.save(path)
    return path


def make_multipage(path: Path, pages: int = 3) -> Path:
    """Две страницы, склеенные вертикально: имитация разворота."""
    page = Image.new("RGB", (1240, 1754), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    font = load_font(28)
    draw.text((120, 120), "СТРАНИЦА ДОГОВОРА", font=load_font(36), fill=(0, 0, 0))
    y = 300
    for i in range(10):
        draw.text((120, y), f"Пункт {i + 1} договора на поставку оборудования.", font=font, fill=(40, 40, 40))
        y += 100

    sheet = Image.new("RGB", (1240, 1754 * pages + 40 * (pages - 1)), (200, 200, 200))
    for index in range(pages):
        sheet.paste(page, (0, index * (1754 + 40)))
    sheet.save(path)
    return path


# --- Эталоны непокрытых классов --------------------------------------------

SCREENSHOT_EXPECTED = {
    "код_ошибки": "8842",
    "сервер": "prod",
    "порт": "8081",
    "раздел": "уведомления",
    "заголовок": "настройки",
}

HANDWRITTEN_EXPECTED = {
    "кому": "смирнов",
    "дата": "14.03.2026",
    "товар": "краска",
    "сумма": "24500",
    "телефон": "916",
}

CJK_RECEIPT_EXPECTED = {
    "итого": "9740",
    "первая_позиция": "3990",
    "вторая_позиция": "1250",
    "третья_позиция": "4500",
    "телефон": "67891234",
}

MULTIPAGE_EXPECTED = {
    "заголовок": "страница договора",
    "пункт_1": "пункт 1",
    "пункт_4": "пункт 4",
    "пункт_7": "пункт 7",
    "предмет": "оборудовани",
}


def make_screenshot(path: Path, width: int = 1600, height: int = 1000) -> Path:
    """Скриншот приложения с текстом: класс для адаптивного разрешения.

    Фотография сцены читается на 1024 px, но у скриншота текст мелкий и
    контрастный: на 1024 px он становится нечитаемым, и анализ теряет код
    ошибки и значения полей. Инструмент-«фотограф» обязан замечать такие
    картинки и поднимать потолок разрешения.
    """
    image = Image.new("RGB", (width, height), (24, 26, 32))
    draw = ImageDraw.Draw(image)

    # Заголовок окна
    draw.rectangle([0, 0, width, 44], fill=(45, 48, 58))
    draw.text((18, 10), "Панель управления — Настройки экспорта", font=load_font(20), fill=(230, 232, 240))

    # Боковое меню
    draw.rectangle([0, 44, 260, height], fill=(32, 35, 44))
    for i, item in enumerate(["Обзор", "Отчёты", "Уведомления", "Безопасность"]):
        y = 90 + i * 64
        color = (120, 170, 255) if i == 2 else (200, 204, 216)
        draw.text((36, y), item, font=load_font(21), fill=color)

    # Рабочая область: форма
    draw.text((320, 80), "Настройки экспорта", font=load_font(28), fill=(235, 237, 245))
    fields = [
        ("Название сервера", "PROD-01"),
        ("Порт", "8081"),
        ("Каталог выгрузки", "D:/backup/monthly"),
    ]
    y = 150
    for label, value in fields:
        draw.text((320, y), label, font=load_font(20), fill=(160, 165, 180))
        draw.rectangle([320, y + 30, 900, y + 72], fill=(45, 48, 58), outline=(70, 74, 88), width=1)
        draw.text((334, y + 40), value, font=load_font(20), fill=(230, 232, 240))
        y += 110

    draw.rectangle([320, y, 520, y + 44], fill=(70, 120, 220))
    draw.text((352, y + 11), "Сохранить", font=load_font(20), fill=(255, 255, 255))

    # Баннер ошибки с кодом — главное, что обязан прочитать анализ
    draw.rectangle([320, 640, 1520, 720], fill=(96, 34, 34))
    draw.text((344, 656), "Экспорт прерван. Код ошибки: ERR-8842", font=load_font(22), fill=(255, 176, 176))
    draw.text((344, 690), "Повторите операцию или обратитесь в поддержку.", font=load_font(18), fill=(220, 190, 190))

    image.save(path)
    return path


def make_handwritten(path: Path, width: int = 1400, height: int = 1000) -> Path:
    """Записка, написанная рукописным шрифтом, с неровной строкой.

    Честная формулировка класса: это стилизация шрифтами Ink Free / Segoe
    Script с покомпонентным смещением базовой линии, а не скан настоящей
    рукописи. Настоящую рукопись без подходящего корпуса измерить нельзя —
    это отмечено в LIMITS.md.
    """
    image = Image.new("RGB", (width, height), (252, 250, 244))
    draw = ImageDraw.Draw(image)
    font = load_handwriting_font(44)
    rng = random.Random(2026)

    draw.text((100, 80), "Записка на склад", font=load_handwriting_font(52), fill=(20, 20, 60))
    lines = [
        "Кому: Смирнов А.В.",
        "Дата: 14.03.2026",
        "Товар: краска фасадная",
        "Сумма: 24 500 руб.",
        "Телефон: +7 916 402 88 31",
        "Оплата после доставки",
    ]
    y = 220
    for line in lines:
        # Смещение базовой линии: строка от руки никогда не бывает ровной.
        x = 100
        for word in line.split(" "):
            jitter_y = y + rng.randint(-5, 5)
            draw.text((x, jitter_y), word, font=font, fill=(25, 25, 90))
            x += int(draw.textlength(word + " ", font=font))
        y += 110

    image.save(path)
    return path


def make_cjk_receipt(path: Path, width: int = 900, height: int = 1100) -> Path:
    """Китайский чек: нелатинская письменность, посимвольное начертание.

    PIL не делает шейпинг, поэтому арабский и деванагари в синтетике
    некорректны. Китайские иероглифы самостоятельны — начертание честное.
    Цифры в эталоне: именно их OCR обязан прочитать даже при незнакомых
    иероглифах; сколько иероглифов модель узнаёт — тоже измеряется.
    """
    image = Image.new("RGB", (width, height), (250, 248, 242))
    draw = ImageDraw.Draw(image)
    font = load_cjk_font(40)
    font_small = load_cjk_font(32)

    draw.text((180, 80), "阳光超市 — 收据", font=load_cjk_font(48), fill=(0, 0, 0))

    y = 220
    items = [
        ("牛奶 x2", "39.90"),
        ("面包 x1", "12.50"),
        ("鸡蛋 x3", "45.00"),
    ]
    for name, price in items:
        draw.text((120, y), name, font=font, fill=(30, 30, 30))
        draw.text((560, y), price, font=font, fill=(10, 10, 10))
        y += 120

    draw.line([(120, y), (780, y)], fill=(90, 90, 90), width=3)
    y += 60
    draw.text((120, y), "合计", font=font, fill=(0, 0, 0))
    draw.text((560, y), "97.40", font=load_cjk_font(44), fill=(0, 0, 0))
    y += 140
    draw.text((120, y), "电话: 010-6789-1234", font=font_small, fill=(40, 40, 40))
    y += 110
    draw.text((120, y), "谢谢惠顾", font=font_small, fill=(60, 60, 60))

    image.save(path)
    return path


def ensure_images(out_dir: Path | None = None) -> dict[str, Path]:
    """Создать весь сложный корпус (идемпотентно)."""
    out_dir = out_dir or (Path(__file__).resolve().parent / "images")
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(12345)
    paths = {
        "small_print": make_small_print(out_dir / "small_print.png"),
        "dense_table": make_dense_table(out_dir / "dense_table.png"),
        "form": make_form(out_dir / "form.png"),
        "skewed_scan": make_skewed_scan(out_dir / "skewed_scan.png"),
        "low_quality": make_low_quality(out_dir / "low_quality.png"),
        "multipage": make_multipage(out_dir / "multipage.png"),
        "screenshot": make_screenshot(out_dir / "screenshot.png"),
        "handwritten": make_handwritten(out_dir / "handwritten.png"),
        "cjk_receipt": make_cjk_receipt(out_dir / "cjk_receipt.png"),
    }
    for name, path in paths.items():
        size = Image.open(path).size
        print(f"  {name:14s} {size[0]}x{size[1]}  {path.name}")
    return paths


if __name__ == "__main__":
    print("Сложный корпус:")
    ensure_images()

