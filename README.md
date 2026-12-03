# Vision Agent MCP (локальный vision-агент)

Локальный MCP-сервер `vision-agent` — анализ изображений, OCR и извлечение структурированной информации. Получает изображение (фото документа, скриншот, техническая схема, фото товара и т.д.), обрабатывает его локальной моделью **Qwen3VL-4B-Thinking** через `llama-server` и возвращает структурированный ответ на естественном языке.

Исходное изображение никуда не отправляется — всё происходит локально на `127.0.0.1`.

---

## Область применения

MCP-сервер для **локального понимания изображений** без внешних API. Сценарии:
- OCR документов (сканы, фото, скриншоты)
- Анализ технических схем и диаграмм
- Распознавание объектов и сцен
- Извлечение структурированных данных из форм/таблиц
- Описание изображений на естественном языке

---

## Модель

| Параметр | Значение |
|----------|----------|
| **Модель** | Qwen3VL-4B-Thinking-Q4_K_M |
| **Архитектура** | Vision-Language Model (Qwen3-VL family) |
| **Параметры** | ~4B |
| **Размер GGUF (Q4)** | ~2.5 GB |
| **Vision encoder (mmproj Q8_0)** | ~454 MB |
| **VRAM (факт, измерено)** | ~3.8 GB (модель + mmproj + KV-кэш) |
| **Контекст** | 262K tokens (но для изображения эффективно ~8K–16K) |
| **Время загрузки** | ~40 с |

### Замеры

RTX 4060 Laptop (8 GB), Qwen3VL-4B-Thinking-Q4_K_M, изображения 900×700:

Цифры ниже — с ограниченным бюджетом размышлений (см. следующий раздел);
без него вызовы занимали от 30 до 520 секунд.

| Сценарий | Время | Токены (prompt / completion) |
|---|---|---|
| Авто-запуск модели + OCR | ~65 с (из них ~40 с — загрузка) | 768 / ~400 |
| OCR (модель уже в памяти) | ~22 с | 768 / 377 |
| `extract_table` | ~19 с | 610 / 389 |
| OCR документа A4@300dpi | ~28 с | 888 / 424 |
| Повторный вызов (кэш) | ~0.09 с | — |

Главный резерв скорости — не размер модели и не разрешение, а **бюджет
размышлений**: он даёт разницу между 22 секундами и 520.

### Файлы модели

Лежат внутри проекта, путь относительный:

```
models/Qwen3VL-4B-Thinking/
├── Qwen3VL-4B-Thinking-Q4_K_M.gguf          # основная модель (~2.5 GB)
└── mmproj-Qwen3VL-4B-Thinking-Q8_0.gguf     # vision encoder (~454 MB)
```

Источник — [Qwen/Qwen3-VL-4B-Thinking-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking-GGUF)
на HuggingFace (Apache-2.0). SHA-256 обоих файлов зафиксированы в
`deps/manifest.json`; сами файлы в git не лежат — их восстанавливает
`scripts/fetch_deps.py` (см. [Развёртывание](#развёртывание)).

### Почему именно эта модель

1. **Баланс размер/качество** — 4B параметра дают значительно лучшее качество, чем MiniCPM-V 4.6 (~1.2B), при этом помещается на GPU с 6–8 GB VRAM
2. **Thinking mode** — встроенные рассуждения (reasoning) улучшают качество сложных задач: анализ схем, извлечение данных из таблиц, логические выводы по изображению
3. **Свежесть** — Qwen3-VL family (октябрь 2025), актуальные бенчмарки
4. **Официальный GGUF** — полная совместимость с llama.cpp
5. **Многоязычность** — нативная поддержка русского языка

> **Важно про thinking-модель.** Рассуждения модели приходят в отдельном поле
> `reasoning_content` и тратят бюджет `n_predict`. При неограниченном мышлении
> модель иногда **не доходит до ответа вовсе**: замерено 4096 токенов размышлений
> (~390 с) и пустой ответ. Поэтому мышление ограничено явно — см.
> [Мышление и бюджет размышлений](#мышление-и-бюджет-размышлений).

---

## Архитектура

```
analyze_image(path) / analyze_text(text, context)   — общий анализ изображения
ocr_image(path)                                       — извлечение текста (OCR)
describe_image(path)                                  — описание сцены на естественном языке
extract_table(path, description)                      — табличные данные из изображения
server_status() / start_server(...)                   — состояние и явный запуск модели
        │
        ▼
   MCP-сервер (stdio)            vision_agent/server.py      [mcp 2.x / MCPServer]
        │
        ▼
   Orchestrator                  vision_agent/orchestrator.py
   [analyze]  image → base64 + prompt → Qwen3VL → structured response
   [ocr]      image → OCR-prompt → text extraction
   [describe] image → description-prompt → natural language caption
        │
        ├── prompts.py           шаблоны промптов (system/user для каждого инструмента)
        ├── state.py             кэш / runs.jsonl / server_state.json
        ├── config.py            config.yaml + env VAM_*
        ├── errors.py            типы ошибок
        ├── model_server.py      auto-start llama-server + обработчики сбоев
        └── llm_client.py        HTTP-клиент llama-server
```

Ключевой принцип: внешний агент вызывает **один инструмент** и получает структурированный ответ, а не «сырой» вывод модели.

---

## Развёртывание

Проект **самодостаточен**: веса модели и бинарники `llama-server` лежат внутри
папки проекта, а пути к ним относительные. Ничего не нужно искать в
`I:\llama.cpp` или где-либо ещё — клонировали репозиторий и развернули.

### Почему веса не в репозитории

GitHub не принимает в репозиторий файлы крупнее 100 МБ, а модель весит ~3 ГБ и
рантайм — ~660 МБ. Поэтому в git лежат только:

| Что | Где в репозитории | Размер |
|---|---|---|
| Код, конфиги, скрипты, тесты | обычные файлы | ~100 КБ |
| Ссылки + SHA-256 + размеры на веса и рантайм | `deps/manifest.json` | ~4 КБ |
| Скрипт восстановления | `scripts/fetch_deps.py` | ~10 КБ |
| Веса модели | `models/Qwen3VL-4B-Thinking/` | ~3 ГБ *(не в git)* |
| Рантайм llama-server | `runtime/llama-cuda/` | ~660 МБ *(не в git)* |

### Шаг 1. Восстановить зависимости

```bash
py -3 -X utf8 scripts\fetch_deps.py
```

Скрипт скачает и распакует:

* **модель** — `Qwen3VL-4B-Thinking-Q4_K_M.gguf` и `mmproj-...-Q8_0.gguf`
  с [HuggingFace](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking-GGUF);
* **рантайм** — `llama-server.exe` и CUDA-библиотеки из официального релиза
  [llama.cpp b10683](https://github.com/ggml-org/llama.cpp/releases/tag/b10683)
  (Windows x64, CUDA 13.3, ~660 МБ).

Каждый файл сверяется по SHA-256 из манифеста; несовпадение удаляет загрузку и
останавливает скрипт. Повторный запуск безопасен — уже скачанное не трогается.

Нужен только Python: скрипт использует стандартную библиотеку и рассчитан на
запуск **до** `setup.bat`, когда сторонних пакетов ещё нет.

```bash
py -3 -X utf8 scripts\fetch_deps.py --model          # только модель
py -3 -X utf8 scripts\fetch_deps.py --runtime cpu    # рантайм без видеокарты
py -3 -X utf8 scripts\fetch_deps.py --verify         # только проверить, не качать
py -3 -X utf8 scripts\fetch_deps.py --force          # перекачать начисто
```

### Шаг 2. Установить зависимости Python

```bash
pip install -r requirements.txt   # mcp, requests, PyYAML, Pillow
pip install pytest                # для тестов
```

Или просто `setup.bat` — он делает шаг 2 и проверяет конфигурацию.

### Шаг 3. Проверить

```bash
check.bat
```

Должно напечатать `найден` для `llama-server`, `модель` и `mmproj` и показать
собранную команду запуска. Если что-то `НЕ НАЙДЕНО` — вернитесь к шагу 1.

> **Видеокарта.** Вариант `cuda` требует NVIDIA GPU. Без неё берите
> `--runtime cpu`: конфигурация остаётся рабочей, но модель 4B считается в
> десятки раз дольше. Любой сторонний `llama-server.exe` тоже подойдёт —
> положите его в `runtime/llama-cuda/` или задайте `VAM_LLAMA_BIN`.

### Шаг 4. Запуск

```bash
run_mcp.bat
```

Подключение к MCP-клиентам — в [MCP_CLIENTS.md](MCP_CLIENTS.md).

---

## Установка и зависимости

**Требуется Python 3.10+ и MCP SDK 2.x.** Сервер построен на
`mcp.server.mcpserver.MCPServer`; в SDK 1.x декораторы `@server.list_tools()` /
`@server.call_tool()` удалены, поэтому код на 1.x не запустится.

Проверенная связка: Python 3.13.15, mcp 2.2.0, Pillow 12.2.0,
llama-server build 10683 (commit d8f26eec7).

### После git clone

Веса модели и бинарники llama-server в репозитории не хранятся (лимит GitHub
на размер файла). Их восстанавливает `scripts/fetch_deps.py` по
`deps/manifest.json` с проверкой SHA-256:

```bash
# только веса модели (~2.8 ГБ): Qwen3VL-4B-Thinking + mmproj
fetch_models.bat          # Windows
./fetch_models.sh         # Linux/macOS

# то же самое напрямую:
python -X utf8 scripts/fetch_deps.py --model

# модель + рантайм llama.cpp (GPU-сборка b10683):
python -X utf8 scripts/fetch_deps.py

# только проверить то, что уже скачано:
python -X utf8 scripts/fetch_deps.py --verify
```

Затем `setup.bat` / `setup.sh` ставит python-зависимости. Всё, дальше
`run_mcp.bat` / `run_mcp.sh` поднимает MCP-сервер.

---

## Запуск llama-server (модель)

Обычно сервер модели **запускать вручную не нужно**: MCP поднимает его сам при
первом обращении к модели. Если сервер уже слушает порт — он используется как есть.

Ручной запуск:

```powershell
powershell -X utf8 -File scripts\start_server.ps1
```

Пути переопределяются переменными окружения `VAM_LLAMA_BIN`, `VAM_MODEL_PATH`,
`VAM_MMPROJ_PATH`, `VAM_PORT`.

---

## Авто-запуск модели и обработчики

Перед первым обращением к Qwen3VL MCP вызывает `ensure_server()` (`vision_agent/model_server.py`):

- сервер отвечает на `/health` → ничего не запускается (быстрый путь);
- сервера нет → MCP запускает `llama-server.exe` с параметрами для vision-модели и ждёт `/health`;
- параллельные вызовы не поднимают второй сервер: старт защищён single-flight замком, ожидающие потоки получают результат (или ошибку) того, кто поднимал сервер;
- если процесс упал сразу после старта — ошибка возвращается немедленно, с хвостом лога, а не после ожидания полного таймаута.

### Конфигурация `server_launch`

Пути в `config.yaml` **относительные** и отсчитываются от корня репозитория
(`vision_agent/config.py`, функция `resolve_path`). Поэтому проект не привязан
к машине автора и запускается из любого рабочего каталога. Абсолютные пути
работают как раньше; переопределение через `VAM_*` всегда даёт приоритет.

```yaml
server_launch:
  auto_start: true
  llama_bin: "runtime/llama-cuda/llama-server.exe"
  model_path: "models/Qwen3VL-4B-Thinking/Qwen3VL-4B-Thinking-Q4_K_M.gguf"
  mmproj_path: "models/Qwen3VL-4B-Thinking/mmproj-Qwen3VL-4B-Thinking-Q8_0.gguf"
  host: "127.0.0.1"
  port: 8081
  ctx: 8192                           # контекст для vision (изображения не требуют 262K)
  gpu_layers: 99
  startup_timeout_sec: 300
  health_poll_sec: 1.0
  allow_ram_fallback: true
  keep_alive_on_exit: true            # не убивать llama-server при выходе из агента
  detach_from_job: "auto"             # auto/true -> новая группа процессов (Windows)
  detect_model_mismatch: true         # сверять загруженную модель с model.expected_substring

  # Параметры запуска llama-server.
  # <model_path> и <mmproj_path> подставляются автоматически.
  extra_args:
    [
      "-fa", "on",
      "--no-cache-prompt",
      "--temp", "0.3",
      "--top-p", "0.9",
      "--repeat-penalty", "1.15",
      "--batch-size", "512",
      "-ctk", "q8_0",                 # KV-кэш K: держим в q8_0 (чувствителен к квантизации)
      "-ctv", "q4_0",                 # KV-кэш V: q4_0 экономит VRAM без заметной потери
      "--mmproj", "<mmproj_path>",     # vision encoder (автоматически подставляется)
    ]
```

Переменные окружения: `VAM_*` (например `VAM_PORT`, `VAM_CTX`, `VAM_MODEL_PATH`,
`VAM_STATE_DIR`, `VAM_AUTO_START`, `VAM_DETECT_MODEL_MISMATCH`).

### Сборка командной строки

Команда собирается из фиксированной базы (`--model`, `--host`, `--port`,
`--ctx-size`, `-ngl`) плюс `extra_args`. При разборе `extra_args`:

- `<model_path>` и `<mmproj_path>` подставляются автоматически;
- флаги с **пустым значением отбрасываются** — так отсекаются устаревшие
  аргументы вроде `["--image", ""]`, которых больше нет в свежих сборках;
- отрицательные числа (`--threads -1`) распознаются как значения, а не как флаги.

Готовую команду можно посмотреть заранее: поле `command` в ответе `server_status()`.

> **Про флаги llama.cpp.** Конкретные сборки различаются. В проверенной сборке
> 10683 `--image` удалён, а `--cache-type` переименован в `-ctk` / `-ctv`, причём
> `q4_k_m` среди допустимых значений нет (f32, f16, bf16, q8_0, q4_0, q4_1,
> iq4_nl, q5_0, q5_1). Если после правки конфига сервер не поднимается,
> смотрите хвост лога в `.vision/logs/llama-server-<ts>.log` — агент возвращает
> его в поле `log_tail` ошибки.

### Ключевое отличие от bonsai-compression

llama-server для vision-модели требует **vision encoder** (`--mmproj`). Этот путь
подставляется в `extra_args` автоматически при запуске. Изображение передаётся не
как файл на диске, а через API llama-server в виде data URI.

---

## Инструменты MCP

| Инструмент | Параметры | Назначение |
|---|---|---|
| `analyze_image(path)` | `path: str` | Общий анализ изображения — что изображено, ключевые элементы, контекст |
| `ocr_image(path)` | `path: str` | Извлечение всего текста с изображения (OCR) |
| `describe_image(path)` | `path: str` | Подробное описание сцены на естественном языке |
| `extract_table(path, description)` | `path: str, description: str = ""` | Извлечение табличных данных из скана/фото |
| `find_in_image(path, query)` | `path: str, query: str` | Поиск конкретного фрагмента на изображении |
| `server_status()` | — | Состояние llama-server без запуска (диагностика) |
| `start_server(force_ram, force_restart)` | `force_ram: bool = false, force_restart: bool = false` | Явный старт/перезапуск модели |

Обязательным аргументом является только `path` (и `query` у `find_in_image`).
Флаги у `start_server` необязательны — иначе клиент был бы обязан передавать оба
при каждом вызове.

### Описание инструментов

#### `analyze_image(path)`
Общий анализ изображения. Модель описывает содержимое, выделяет ключевые элементы,
понимает контекст и отношения между объектами.

```json
// Вход
{"path": "C:\\screenshots\\diagram.png"}

// Выход
{
  "image_path": "C:\\screenshots\\diagram.png",
  "analysis": "На изображении представлена архитектурная схема микросервисов...",
  "key_elements": ["API Gateway", "Auth Service", "Database"],
  "confidence": "high"
}
```

#### `ocr_image(path)`
Извлечение всего текста с изображения. Работает со сканами, фото документов,
скриншотами, рукописным текстом.

```json
// Вход
{"path": "C:\\docs\\invoice_scan.jpg"}

// Выход
{
  "image_path": "C:\\docs\\invoice_scan.jpg",
  "text": "ИНВОЙС №12345\nДата: 01.01.2026\nПоставщик: ООО \"Компания\"\n...",
  "language_detected": "ru",
  "confidence": "high"
}
```

#### `describe_image(path)`
Подробное описание сцены на естественном языке. Подходит для описания фотографий,
картинок, UI-макетов.

```json
// Вход
{"path": "C:\\photos\\street.jpg"}

// Выход
{
  "image_path": "C:\\photos\\street.jpg",
  "description": "Уличная сцена в вечернее время. На переднем плане — тротуар...",
  "tags": ["urban", "evening", "street photography"]
}
```

#### `extract_table(path, description)`
Извлечение табличных данных из изображения. Если `description` задан — модель
фокусируется на указанных полях.

```json
// Вход
{"path": "C:\\docs\\price_list.png", "description": "Наименование, цена, количество"}

// Выход
{
  "image_path": "C:\\docs\\price_list.png",
  "table": [
    {"Наименование": "Товар А", "Цена": "1500 ₽", "Количество": "10"},
    {"Наименование": "Товар Б", "Цена": "3200 ₽", "Количество": "5"}
  ],
  "rows_extracted": 2
}
```

#### `find_in_image(path, query)`
Поиск конкретного фрагмента на изображении: номер счёта, адрес, нужный объект
или значение. В отличие от `ocr_image` модель не переписывает документ целиком,
а ищет именно то, что запрошено, и указывает, где нашла.

Если совпадений нет, возвращается `found: false` — модель обязана сказать прямо,
что искомого нет, а не домысливать. Значение `found` приводится в соответствие
с фактическим числом совпадений: если модель написала `found: true`, но не
вернула ни одного `matches`, агент вернёт `false`.

```json
// Вход
{"path": "C:\\docs\\invoice.png", "query": "номер счёта и дата"}

// Выход
{
  "image_path": "C:\\docs\\invoice.png",
  "found": true,
  "matches": [
    {"text": "12345", "location": "верхняя часть, заголовок", "details": "номер счёта"},
    {"text": "01.01.2026", "location": "строка под заголовком", "details": "дата"}
  ],
  "matches_count": 2,
  "comment": "Реквизиты указаны в шапке документа",
  "confidence": "high"
}
```

#### `server_status()`
Ничего не запускает — только диагностика. Возвращает состояние порта, загруженную
модель, доступность vision-модальности, наличие файлов и **полную команду запуска**.

```json
{
  "running": true, "reachable": true, "port": 8081, "host": "127.0.0.1",
  "pid": 17216, "mode": "started_gpu", "log_path": ".vision/logs/llama-server-20261002-140512.log",
  "model_expected": "Qwen3VL-4B-Thinking-Q4_K_M",
  "model_loaded": "...\\models\\Qwen3VL-4B-Thinking\\Qwen3VL-4B-Thinking-Q4_K_M.gguf",
  "vision": {"vision": true, "video": true, "audio": false},
  "auto_start": true,
  "files": {"llama_bin": true, "model_path": true, "mmproj_path": true},
  "command": ["...llama-server.exe", "--model", "..."]
}
```

---

## Параметры llama-server для vision-модели

### Критические параметры запуска

```bash
llama-server \
  --model <gguf_path> \
  --mmproj <mmproj_path> \
  --host 127.0.0.1 --port 8081 \
  --ctx-size 8192 \
  -ngl 99 \
  -fa on \
  --temp 0.3 \
  --top-p 0.9 \
  --repeat-penalty 1.15 \
  --batch-size 512 \
  -ctk q8_0 -ctv q4_0
```

### Передача изображения

Запрос идёт на **`/v1/chat/completions`**, а не на `/completion`. Это проверено на
практике: `/completion` принимает `image_data` без ошибки, но не подставляет
картинку в контекст — модель отвечает «я не могу видеть изображения», а счётчик
`tokens_evaluated` показывает только текст промпта. OpenAI-совместимый эндпоинт
работает штатно:

```json
{
  "messages": [
    {"role": "system", "content": "Ты — инструмент OCR. ..."},
    {"role": "user", "content": [
      {"type": "text", "text": "Извлеки весь текст с изображения."},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<...>"}}
    ]}
  ],
  "max_tokens": 4096,
  "temperature": 0.3,
  "stream": false
}
```

Разделение system/user обязательно: system-сообщение обрабатывается шаблоном
диалога модели иначе, чем текст в пользовательском сообщении.

### Обработка изображений на клиенте

Перед отправкой изображения приводятся к RGB и пережимаются в JPEG:
- Максимальная сторона: 1024px (настраивается)
- Соотношение сторон сохраняется
- Качество JPEG: 85%
- Base64-кодирование, обёртка `data:image/jpeg;base64,`
- Факт уменьшения попадает в поле `warnings` ответа

---

## Промпты

### System prompts

```python
# analyze_image — общий анализ
ANALYZE_SYSTEM_PROMPT = """Ты — помощник для анализа изображений. Опиши что изображено,
выдели ключевые элементы и их взаимосвязи. Отвечай на языке пользователя."""

# ocr_image — извлечение текста
OCR_SYSTEM_PROMPT = """Ты — инструмент OCR. Извлеки ВЕСЬ текст с изображения максимально точно.
Сохраняй структуру: переносы строк, абзацы, списки. Не добавляй интерпретаций — только то, что написано."""

# describe_image — описание сцены
DESCRIBE_SYSTEM_PROMPT = """Ты — помощник для описания изображений. Дай подробное описание
сцены на естественном языке: объекты, цвета, композицию, атмосферу, текст если есть."""

# extract_table — извлечение таблиц
TABLE_SYSTEM_PROMPT = """Ты — инструмент для извлечения табличных данных. Преобразуй таблицу
с изображения в структурированный формат. Сохраняй все строки и столбцы."""
```

### User prompt и формат ответа

`analyze_image`, `describe_image` и `extract_table` просят **строго JSON** в блоке
```json — иначе нечего разбирать в `key_elements` / `tags` / `table`. `ocr_image`
остаётся обычным текстом, иначе потеряются переносы строк.

Парсер терпим к вариантам модели: принимает блок с ```json и без, JSON с
пояснениями вокруг, одинарные кавычки. Если JSON не распознан, инструмент не
падает — он отдаёт весь ответ в `content`, а `key_elements`/`tags` останутся пустыми.

---

## Формат результата

Все инструменты возвращают JSON с общими полями метаданных:

```json
{
  "image_path": "C:\\docs\\scan.jpg",
  "model": "Qwen3VL-4B-Thinking-Q4_K_M",
  "context": 8192,
  "content": "...ответ модели...",
  "wall_time_sec": 18.7,
  "prompt_tps": 34.6,
  "gen_tps": 19.0,
  "total_prompt_tokens": 648,
  "total_completion_tokens": 355,
  "degenerate_retries": 0,
  "cache_hit": false,
  "final_fallback": false,
  "final_fallback_reason": null
}
```

Дополнительные поля зависят от инструмента: `table` и `rows_extracted` для
`extract_table`, `text` и `language_detected` для `ocr_image`, `analysis` и
`key_elements` для `analyze_image`, `description` и `tags` для `describe_image`.
При уменьшении изображения добавляется `warnings`.

### Поле `confidence`

Для инструментов с JSON-схемой значение берётся из ответа модели. Если модель его
не вернула, используется запасная оценка: **`low`**, если генерация оборвалась по
лимиту токенов (`finish_reason: "length"` — текст вырезан на полуслове), иначе
`high`/`medium` по объёму осмысленного ответа. Длина сама по себе — слабый сигнал
(короткий корректный OCR бывает у пустых форм), поэтому решающим является именно
факт обрыва.

---

## Защита от вырождения

Аналогично bonsai-compression: degeneration guard с проверкой повторов n-грамм.

```yaml
degeneration:
  threshold: 0.05                     # порог доли повтора n-грамм
  ngram_size: 4                       # размер n-грамм для проверки
  min_repeat_count: 3                 # сколько раз должен повториться n-грамм
  min_words: 24                       # короче — не проверяем (статистика неустойчива)
  retry_temperature_delta: 0.15
  retry_repeat_penalty_delta: 0.05
  min_response_tokens: 20
  max_retries: 2
  short_answer_min_prompt_tokens: 100
```

Считаются именно 4-граммы, а не биграммы: в коротком связном тексте биграммы
повторяются естественно («и в», «что это»), и порог 0.05 срабатывал бы на
нормальном ответе. Дополнительно требуется, чтобы n-грамм повторился минимум
`min_repeat_count` раз, а текст был длиннее `min_words` слов — иначе доля повтора
на маленькой выборке статистически неустойчива и ретрай только зря потратит время.

Каждый ретрай повышает параметры: `temperature +0.15` за попытку, `repeat_penalty +0.05`.

### Защита от пустых/коротких ответов

Проверка после каждой генерации:
- Пустой ответ → ретрай
- Ответ короче `min_response_tokens` при входе ≥ `short_answer_min_prompt_tokens` → ретрай
- После `max_retries` неудач включается `final_fallback`: упрощённый промпт без
  JSON-требований и с более жёсткими параметрами. В ответе выставляются
  `final_fallback: true` и `final_fallback_reason`
- Если и упрощённый запрос не дал текста — наружу отдаётся ошибка, а не мусор

---

## Состояние и кэш

В каталоге `.vision/` (настраивается `VAM_STATE_DIR`):

- `cache/<sha256>.json` — готовый результат. Ключ = SHA-256 от пути к файлу + хеш
  **содержимого** изображения + имя инструмента + подпись модели и параметров
  генерации + версия агента. Повторный вызов → `cache_hit: true`. Изменился файл
  или параметры — кэш автоматически инвалидируется.
- `runs.jsonl` — журнал всех запусков с метриками, включая неудачные.
- `logs/llama-server-<ts>.log` — лог сервера; его хвост попадает в ошибки запуска.
- `server_state.json` — запись о запущенном сервере.

---

## Обработчики нештатных ситуаций

| № | Сценарий | Поведение |
|---|---|---|
| 1 | `/health` отвечает | быстрый путь, без запуска |
| 2 | порт занят (чужой процесс) | `error`, `code=port_busy`, подсказка в `hint` |
| 3 | llama-server с другой моделью | `error`, `code=model_mismatch`, подсказка `start_server(force_restart=true)` |
| 4 | нет `llama-server.exe` | `code=binary_missing` |
| 5 | нет файла модели или mmproj | `code=model_file_missing` / `code=mmproj_missing` |
| 6 | GPU-старт упал + `allow_ram_fallback=true` | авто-ретрай `-ngl 0`. Отсутствующие файлы повтором **не** лечатся — ошибка выходит сразу |
| 7 | старт не поднялся за timeout | `error`, `code=startup_timeout`, `log_path` и `log_tail` в ответе |
| 8 | процесс упал сразу после старта | `error`, `code=server_launch_failed` + `returncode` + `log_tail`, **без** ожидания таймаута |
| 9 | параллельные вызовы при старте | single-flight lock; ожидающие получают результат или ту же ошибку |
| 10 | `VAM_AUTO_START=0`, сервера нет | `code=server_not_running` |
| 11 | ошибка загрузки изображения | `code=image_read_error`, `details.path` |
| 12 | изображение больше `max_dimension` | автоматический ресайз с предупреждением в `warnings` |
| 13 | бюджет токенов исчерпан на размышления | пустой `content` → ретрай → `final_fallback` |
| 14 | HTTP-ошибка или таймаут `/v1/chat/completions` | `code=completion_error` / `code=timeout_error`; таймаут ретраится один раз |

---

## Структура проекта

```
vision-agent-mcp/
├── config.yaml                    # конфигурация (модель, порт, пути, параметры)
├── requirements.txt               # зависимости
├── pytest.ini                     # настройки тестов
├── scripts/
│   ├── run_mcp_server.py          # точка входа MCP-сервера
│   └── start_server.ps1           # ручной запуск llama-server
## Структура проекта

```
vision-agent-mcp/
├── config.yaml                    # конфигурация (модель, порт, пути, параметры)
├── requirements.txt               # зависимости
├── pytest.ini                     # настройки тестов
├── .mcp.json                      # готовый конфиг MCP-сервера
├── setup.bat                      # установка: зависимости + веса + рантайм
├── run_mcp.bat                    # запуск MCP-сервера (stdio)
├── check.bat                      # диагностика без запуска модели
├── deps/
│   ├── manifest.json              # ссылки, размеры и SHA-256 весов и рантайма
│   └── manifest.schema.json       # схема манифеста
├── models/                        # НЕ в git — восстанавливает fetch_deps.py
│   └── Qwen3VL-4B-Thinking/       # основная модель + vision encoder
├── runtime/                       # НЕ в git — восстанавливает fetch_deps.py
│   └── llama-cuda/                # llama-server.exe + CUDA-библиотеки
├── scripts/
│   ├── fetch_deps.py              # скачивание весов и рантайма с проверкой SHA-256
│   ├── run_mcp_server.py          # точка входа MCP-сервера
│   ├── check_config.py            # проверка конфигурации и файлов
│   └── start_server.ps1           # ручной запуск llama-server
├── vision_agent/
│   ├── __init__.py
│   ├── server.py                  # MCP stdio handler + TOOL_REGISTRY
│   ├── orchestrator.py            # пайплайн обработки изображений
│   ├── prompts.py                 # system/user промпты для каждого инструмента
│   ├── model_server.py            # auto-start llama-server, single-flight lock
│   ├── llm_client.py              # HTTP-клиент к llama-server
│   ├── config.py                  # config.yaml + env VAM_* + resolve_path
│   ├── errors.py                  # типы ошибок
│   └── state.py                   # кэш, runs.jsonl, server_state.json
├── bench/                         # бенчмарк качества и скорости
└── tests/
    ├── conftest.py                # фикстуры: изоляция state_dir, тестовые изображения
    ├── stub_llama_server.py       # заглушка llama-server для тестов протокола
    ├── make_test_images.py        # генерация изображений для теста на реальной модели
    ├── test_config.py             # конфигурация и переопределения VAM_*
    ├── test_llm_client.py         # кодирование изображений, пейлоад, метрики, ошибки
    ├── test_model_server.py       # сборка команды, авто-старт, обработчики ошибок
    ├── test_orchestrator.py       # кэш, парсинг, ретраи, метрики
    ├── test_server.py             # реестр инструментов, схемы, формат ответов
    ├── test_e2e_protocol.py       # реальный MCP-клиент по stdio (на заглушке)
    └── test_e2e_real_model.py     # то же на настоящей модели (по флагу)
```

---

## Тесты

```bash
# Юнит-тесты и протокольный E2E на заглушке — ~20 с, модель не нужна
python -X utf8 -m pytest
`/v1/chat/completions` и **проверяет наличие картинки в запросе** — так
регрессия «модель не видит изображение» ловится без загрузки весов.

---

## Как добавить новый инструмент MCP

1. Напишите обработчик в `vision_agent/server.py`:

   ```python
   async def my_vision_tool(path: str, description: str = "") -> dict[str, Any]:
       """Описание инструмента."""
       if not path:
           return {"error": "Missing 'path' parameter", "code": "invalid_arguments"}
       return await _dispatch(process_image, path, "my_tool", description=description)
   ```

2. Добавьте запись в `TOOL_REGISTRY`:

   ```python
   TOOL_REGISTRY = [
       ...,
       {"name": "my_vision_tool", "description": "…", "handler": my_vision_tool},
   ]
   ```

3. Добавьте промпты в `vision_agent/prompts.py`: `get_system_prompt`,
   `build_user_prompt`, `FALLBACK_PROMPTS`, `TOOL_FIELDS` и ветку разбора
   ответа в `orchestrator.build_result`.

JSON-схема инструмента выводится SDK из сигнатуры обработчика, дублировать
`inputSchema` вручную не нужно.

---

## Сравнение с bonsai-compression

| Аспект | bonsai-compression | vision-agent |
|--------|-------------------|--------------|
| **Вход** | Текст / файл на диске | Изображение (файл) |
| **Модель** | Bonsai-8B-Q1_0 (текст) | Qwen3VL-4B-Thinking-Q4_K_M (vision+text) |
| **Доп. файл модели** | Нет | mmproj (~454 MB) |
| **Контекст** | 32K (текстовые чанки) | 8K (изображение + промпт) |
| **Транспорт к модели** | `/completion` | `/v1/chat/completions` (base64 data URI) |
| **Чанкинг** | Структурный split документа | Не нужен (одно изображение = один запрос) |
| **Кэш** | По SHA-256 содержимого текста | По пути + SHA-256 содержимого изображения + модели |
| **Транспорт MCP** | stdio MCP | stdio MCP |
| **Авто-старт** | llama-server (текст) | llama-server (--mmproj) |
| **Защита от вырождения** | Degeneration guard + final_fallback | Аналогично, по 4-граммам |

---

## Запуск

```bash
# Запуск MCP-сервера
python -X utf8 scripts\run_mcp_server.py

# Проверка статуса (после первого вызова любого инструмента)
# server_status() вернёт: {"running": true, "mode": "started_gpu", ...}
```

Подключение к MCP-клиенту (например, к Claude Code):

```json
# Запуск MCP-сервера
python -X utf8 scripts\run_mcp_server.py

# Проверка статуса (после первого вызова любого инструмента)
# server_status() вернёт: {"running": true, "mode": "started_gpu", ...}
```

### Быстрый старт на Windows

```bat
setup.bat     :: установка зависимостей и проверка конфигурации (один раз)
run_mcp.bat   :: запуск MCP-сервера — этот файл указываете клиенту
check.bat     :: диагностика: конфигурация, файлы, команда запуска модели
```

Готовый конфиг для Claude Code и Claude Desktop лежит в `.mcp.json`.

> Файлы `.bat` намеренно без кириллицы: `cmd.exe` читает пакетные файлы в
> системной кодировке, и не-ASCII символы превращаются в команды. Весь русский
> текст выводит Python, запущенный с `-X utf8`.

Подключение к агентам — полный список в [MCP_CLIENTS.md](MCP_CLIENTS.md),
универсальный блок такой:

```json
{
  "mcpServers": {
    "vision-agent": {
      "type": "stdio",
      "command": "cmd.exe",
      "args": ["/c", "run_mcp.bat"]
    }
  }
}
```

---

## Разрешение изображения и чанкинг
