"""Предобработка изображений перед кодированием.

Замер показал, что основное время уходит не на генерацию, а на кодирование
картинки vision-энкодером: при 2048 px оно занимает 156 с против 21 с на
1024 px. Поэтому выигрыш даёт не увеличение разрешения, а подготовка
изображения так, чтобы оно читалось на низком разрешении.

Что здесь есть и почему именно это:

  * нормализация контраста — для плоских сканов и фотографий: на сером
    фоне текст сливается, и энкодер видит его хуже;
  * резкость — компенсирует смягчение от уменьшения;
  * перевод в градации — контраст важнее цвета для документов и дешевле по
    пикселям.

Чего здесь нет: выравнивания наклона. Оно было реализовано и выброшено —
оценка угла по профилю проекций систематически смещалась (суммы яркости по
строкам зависят от числа считанных пикселей, и максимум уезжал на предельный
угол даже у ровного документа), а измеренной пользы не было: скан с наклоном
читается с точностью 1.00 и без него. Если у вас документы с сильным
наклоном, их стоит предварительно выравнивать чем-то внешним.
"""

from typing import Any

from PIL import Image, ImageFilter, ImageOps


def normalize_contrast(img: Image.Image, cutoff: float = 1.0) -> Image.Image:
    """Растянуть контраст по гистограмме.

    На сером скане с низкой контрастностью текст сливается с фоном, и
    энкодер видит его хуже, чем на контрастном оригинале.
    """
    return ImageOps.autocontrast(img.convert("RGB"), cutoff=cutoff)


def unsharp(
    img: Image.Image,
    radius: float = 1.4,
    percent: int = 150,
    threshold: int = 3,
) -> Image.Image:
    """Подчеркнуть контуры — компенсирует смягчение при уменьшении."""
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))


def apply_preprocessing(img: Image.Image, settings: dict[str, Any] | None) -> tuple[Image.Image, dict]:
    """Применить включённые шаги и вернуть изображение с отчётом."""
    if not settings:
        return img, {"applied": []}

    applied: list[str] = []

    if settings.get("grayscale"):
        img = img.convert("L").convert("RGB")
        applied.append("grayscale")

    if settings.get("autocontrast"):
        img = normalize_contrast(img, cutoff=float(settings.get("autocontrast_cutoff", 1.0)))
        applied.append("autocontrast")

    if settings.get("unsharp"):
        img = unsharp(
            img,
            radius=float(settings.get("unsharp_radius", 1.4)),
            percent=int(settings.get("unsharp_percent", 150)),
        )
        applied.append("unsharp")

    return img, {"applied": applied}


def settings_from_config(cfg: dict) -> dict[str, Any] | None:
    """Достать настройки предобработки из конфигурации."""
    settings = cfg.get("preprocessing") or {}
    return settings or None


def detail_density(img: Image.Image, max_side: int = 1024, edge_threshold: int = 192) -> float:
    """Оценить «текстовость» картинки: доля сильных граней на миниатюре.

    Дешёвая эвристика для адаптивного разрешения. Логика: у документа каждая
    буква обведена контрастным контуром, у сглаженной фотографии сильных
    граней мало. Порог отсечки высокий (192 из 255) намеренно: слабые грани
    создаёт и сенсорный шум, который на реальном фото покрывает весь кадр —
    по суммарной доле граней шумное фото неотличимо от текста (замерено:
    зашумлённая сцена даёт 0.40 при пороге 24, документы 0.02–0.07). Сильные
    грани шум не пробивает: та же сцена с шумом даёт 0.0015, документы —
    0.003–0.047.

    Честная оговорка: порог решения (dense_threshold) разведён на
    синтетическом корпусе, где «фото» — плоская заливка, и на реальных
    фотографиях с травой и листвой может срабатывать иначе. Поэтому режим
    auto по умолчанию выключен: включайте после проверки на своём корпусе
    (`bench/run.py --stage adaptive`). Стоимость ложного срабатывания —
    время кодирования; стоимость пропуска — потерянный текст.
    """
    try:
        thumb = img.convert("L")
        thumb.thumbnail((max_side, max_side))
        thumb = ImageOps.autocontrast(thumb)
        edges = thumb.filter(ImageFilter.FIND_EDGES)
        hist = edges.histogram()
    except (OSError, ValueError):
        return 0.0

    total = sum(hist)
    if not total:
        return 0.0
    return sum(hist[edge_threshold:]) / total

