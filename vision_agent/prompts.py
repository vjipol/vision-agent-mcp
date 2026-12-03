"""System и user промпты для каждого инструмента Vision Agent MCP."""

import json

# --- System prompts ---

ANALYZE_SYSTEM_PROMPT = (
    "Ты — помощник для анализа изображений. Опиши что изображено, "
    "выдели ключевые элементы и их взаимосвязи. Отвечай на языке пользователя."
)

OCR_SYSTEM_PROMPT = (
    "Ты — инструмент OCR. Извлеки ВЕСЬ текст с изображения максимально точно. "
    "Сохраняй структуру: переносы строк, абзацы, списки. Не добавляй интерпретаций — только то, что написано."
)

DESCRIBE_SYSTEM_PROMPT = (
    "Ты — помощник для описания изображений. Дай подробное описание "
    "сцены на естественном языке: объекты, цвета, композицию, атмосферу, текст если есть."
)

TABLE_SYSTEM_PROMPT = (
    "Ты — инструмент для извлечения табличных данных. Преобразуй таблицу "
    "с изображения в структурированный формат. Сохраняй все строки и столбцы."
)

SEARCH_SYSTEM_PROMPT = (
    "Ты — инструмент поиска по изображению. Пользователь описывает, что нужно найти. "
    "Внимательно осмотри изображение и найди все подходящие места. Если искомого нет — "
    "так и скажи прямо, не выдумывай. Найденный текст переписывай дословно, как он выглядит "
    "на изображении."
)

# Инструкция по формату ответа: без неё парсить структурированные поля нечем.
JSON_OUTPUT_RULES = (
    "Ответь СТРОГО одним JSON-объектом без пояснений, в блоке ```json ... ```. "
    "Никакого текста вне блока. Значения записывай так, как они выглядят на изображении, "
    "не переводя и не сокращая."
)

# --- User prompts ---

ANALYZE_USER_PROMPT = (
    "Проанализируй изображение: опиши содержимое, выдели ключевые элементы и их взаимосвязи.\n"
    f"{JSON_OUTPUT_RULES}\n"
    + 'Схема ответа: {"analysis": "подробное описание", "key_elements": ["элемент", ...], '
    '"confidence": "high|medium|low"}'
)

OCR_USER_PROMPT = (
    "Извлеки весь текст с изображения. Сохрани структуру оригинала: переносы строк, "
    "абзацы, списки, таблицы. Не описывай изображение. Если текста нет — напиши ровно: НЕТ ТЕКСТА"
)

DESCRIBE_USER_PROMPT = (
    "Дай подробное описание сцены на изображении на естественном языке.\n"
    f"{JSON_OUTPUT_RULES}\n"
    + 'Схема ответа: {"description": "подробное описание сцены", "tags": ["тег", ...]}'
)

# Схема ответа для extract_table. Собирается конкатенацией, а не через
# str.format: JSON-схема содержит фигурные скобки, которые format() принял бы
# за плейсхолдеры.
TABLE_SCHEMA_HINT = (
    'Схема ответа: {"table": [{"Столбец 1": "значение", "Столбец 2": "значение"}], "rows_extracted": 0}'
)

TABLE_USER_PROMPT_HEAD = "Извлеки табличные данные с изображения. "

# --- Поиск по изображению ---

# Схема ответа find_in_image. Собирается конкатенацией, а не через str.format:
# JSON-схема содержит фигурные скобки, которые format() принял бы за плейсхолдеры.
SEARCH_SCHEMA_HINT = (
    'Схема ответа: {"found": true, "matches": [{"text": "дословный фрагмент", '
    '"location": "где на изображении", "details": "что именно найдено"}], '
    '"comment": "краткий вывод"}, "confidence": "high|medium|low"}'
)

SEARCH_USER_PROMPT_HEAD = "Найди на изображении: "

# Упрощённые промпты для final_fallback после неудачных ретраев
FALLBACK_PROMPTS = {
    "analyze_image": "Кратко опиши, что изображено на картинке, одним абзацем текста. Без JSON.",
    "ocr_image": "Перепиши весь текст с картинки как есть, построчно. Без комментариев.",
    "describe_image": "Опиши картинку одним абзацем текста. Без JSON.",
    "extract_table": "Перепиши таблицу с картинки построчно через запятую, начиная с заголовков. Без JSON.",
    "find_in_image": "Ответь одним предложением: что нашлось или что не нашлось. Без JSON.",
}

# Поля, которые парсер ожидает увидеть в JSON-ответе
TOOL_FIELDS = {
    "analyze_image": ("analysis", "key_elements"),
    "ocr_image": ("text", "language_detected"),
    "describe_image": ("description", "tags"),
    "extract_table": ("table", "rows_extracted"),
    "find_in_image": ("found", "matches", "comment"),
}

_IMAGE_TOOLS = ("analyze_image", "ocr_image", "describe_image", "extract_table", "find_in_image")


class UnknownToolError(ValueError):
    """Запрошен промпт для несуществующего инструмента."""


def get_system_prompt(tool_name: str) -> str:
    """Системный промпт инструмента."""
    prompts = {
        "analyze_image": ANALYZE_SYSTEM_PROMPT,
        "ocr_image": OCR_SYSTEM_PROMPT,
        "describe_image": DESCRIBE_SYSTEM_PROMPT,
        "extract_table": TABLE_SYSTEM_PROMPT,
        "find_in_image": SEARCH_SYSTEM_PROMPT,
    }
    if tool_name not in prompts:
        raise UnknownToolError(f"Unknown tool name: {tool_name}")
    return prompts[tool_name]


def build_user_prompt(tool_name: str, description: str = "") -> str:
    """User-промпт инструмента с учётом уточнения пользователя."""
    if tool_name == "analyze_image":
        return ANALYZE_USER_PROMPT
    if tool_name == "ocr_image":
        return OCR_USER_PROMPT
    if tool_name == "describe_image":
        return DESCRIBE_USER_PROMPT
    if tool_name == "extract_table":
        desc_part = f"Особое внимание удели полям: {description}.\n" if description else ""
        return TABLE_USER_PROMPT_HEAD + desc_part + JSON_OUTPUT_RULES + "\n" + TABLE_SCHEMA_HINT
    if tool_name == "find_in_image":
        query = description.strip()
        if not query:
            raise UnknownToolError("Для find_in_image нужно указать, что искать")
        return (
            SEARCH_USER_PROMPT_HEAD
            + query
            + "\n\nОсмотри изображение целиком. Перечисли все места, где это встречается. "
            "Для каждого совпадения укажи bbox — рамку найденного фрагмента в "
            "нормированных координатах [x1, y1, x2, y2] от 0 до 1. "
            "Если не нашёл ничего — верни found: false.\n"
            + JSON_OUTPUT_RULES
            + "\n"
            + SEARCH_SCHEMA_HINT
        )
    raise UnknownToolError(f"Unknown tool name: {tool_name}")


def build_prompts(tool_name: str, description: str = "") -> tuple[str, str]:
    """System и user промпты инструмента отдельными сообщениями.

    Разделение нужно для chat-эндпоинта: system-сообщение обрабатывается
    шаблоном диалога модели иначе, чем обычный текст промпта.
    """
    return get_system_prompt(tool_name), build_user_prompt(tool_name, description)


def build_prompt(tool_name: str, description: str = "") -> str:
    """Полный промпт одной строкой (для логов и упрощённого ретрая)."""
    system_prompt, user_prompt = build_prompts(tool_name, description)
    return f"{system_prompt}\n\n{user_prompt}"


def build_fallback_prompt(tool_name: str) -> str:
    """Упрощённый промпт для финального ретрая."""
    prompt = FALLBACK_PROMPTS.get(tool_name)
    if prompt is None:
        raise UnknownToolError(f"Unknown tool name: {tool_name}")
    return prompt


def expected_fields(tool_name: str) -> tuple[str, ...]:
    """Поля результата, которые пытаемся разобрать из ответа модели."""
    return TOOL_FIELDS.get(tool_name, ())


def supports_json_output(tool_name: str) -> bool:
    """Ожидаем ли JSON-ответ (для OCR — нет, там нужен сырой текст)."""
    return tool_name in _IMAGE_TOOLS and tool_name != "ocr_image"


def describe_schema(tool_name: str) -> str:
    """Человекочитаемое описание ожидаемых полей — для документации и тестов."""
    return json.dumps({tool_name: list(expected_fields(tool_name))}, ensure_ascii=False)
