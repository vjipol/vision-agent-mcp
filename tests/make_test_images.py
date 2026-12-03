"""Генерация тестовых изображений для проверки на реальной модели.

Скрипт самодостаточен: готовит документ с русским текстом, таблицу и сцену,
чтобы было на чём проверить OCR, извлечение таблиц и описание.

Запуск:
    python -X utf8 tests\\make_test_images.py --out .vision\\testdata
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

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


INVOICE_LINES = [
    ("ИНВОЙС № 12345", 40),
    ("Дата: 01.01.2026", 28),
    ("Поставщик: ООО «Компания»", 28),
    ("ИНН: 7701234567", 28),
    ("Покупатель: ИП Иванов И.И.", 28),
    ("Сумма к оплате: 31 000 руб.", 32),
]


def make_document(path: Path) -> Path:
    """Скан документа с русским текстом — основной тест для OCR."""
    image = Image.new("RGB", (900, 700), (252, 251, 247))
    draw = ImageDraw.Draw(image)

    y = 60
    for text, size in INVOICE_LINES:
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


TABLE_ROWS = [
    ("Наименование", "Цена", "Количество"),
    ("Товар А", "1500 руб.", "10"),
    ("Товар Б", "3200 руб.", "5"),
    ("Товар В", "870 руб.", "24"),
]


def make_table(path: Path) -> Path:
    """Простая таблица — тест для extract_table."""
    image = Image.new("RGB", (900, 480), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    title_font = load_font(30)
    cell_font = load_font(26)

    draw.text((60, 40), "Прайс-лист", font=title_font, fill=(10, 10, 15))

    left, top = 60, 120
    col_widths = [420, 200, 200]
    row_height = 70

    for row_index, row in enumerate(TABLE_ROWS):
        x = left
        for col_index, cell in enumerate(row):
            box = [x, top + row_index * row_height, x + col_widths[col_index], top + (row_index + 1) * row_height]
            draw.rectangle(box, outline=(60, 60, 70), width=2)
            draw.text(
                (x + 14, top + row_index * row_height + 20),
                cell,
                font=cell_font,
                fill=(20, 20, 30),
            )
            x += col_widths[col_index]

    image.save(path)
    return path


def make_scene(path: Path) -> Path:
    """Пёстрая сцена — тест для describe_image."""
    image = Image.new("RGB", (800, 600), (135, 190, 235))
    draw = ImageDraw.Draw(image)

    # Небо и трава
    draw.rectangle([0, 380, 800, 600], fill=(96, 142, 78))
    # Солнце
    draw.ellipse([600, 40, 700, 140], fill=(250, 214, 90))
    # Дома
    draw.rectangle([60, 240, 260, 420], fill=(190, 120, 90))
    draw.polygon([(50, 240), (160, 150), (270, 240)], fill=(140, 70, 60))
    draw.rectangle([100, 290, 140, 340], fill=(240, 230, 200))
    draw.rectangle([180, 290, 220, 340], fill=(240, 230, 200))
    draw.rectangle([300, 290, 470, 420], fill=(150, 160, 175))
    draw.polygon([(290, 290), (385, 210), (480, 290)], fill=(100, 110, 125))
    # Дорога
    draw.polygon([(300, 600), (500, 600), (430, 420), (370, 420)], fill=(105, 105, 110))
    # Дерево
    draw.rectangle([640, 400, 665, 480], fill=(90, 65, 45))
    draw.ellipse([600, 320, 710, 420], fill=(70, 125, 60))

    image.save(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Тестовые изображения для vision-agent")
    parser.add_argument("--out", default=".vision/testdata", help="каталог для изображений")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in (make_document(out / "document.png"), make_table(out / "table.png"), make_scene(out / "scene.png")):
        print(f"{path}  ({path.stat().st_size} байт)")


if __name__ == "__main__":
    main()
