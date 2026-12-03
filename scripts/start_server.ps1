# Ручной запуск llama-server для vision-модели Qwen3VL-4B-Thinking.
# Обычно в этом нет необходимости: MCP поднимает сервер сам при первом
# обращении к модели. Пути переопределяются переменными окружения VAM_*.
#
# Относительные пути отсчитываются от корня проекта, поэтому скрипт работает
# из любого каталога. Источник истины по параметрам запуска — config.yaml;
# набор флагов ниже повторяет server_launch.extra_args и должен меняться
# вместе с ним.

$ErrorActionPreference = "Stop"

# Корень проекта: родитель каталога этого скрипта (project/scripts -> project)
$ProjectRoot = Split-Path -Parent $PSScriptRoot

# Относительный путь -> абсолютный от корня проекта; абсолютный не трогаем
function Resolve-ProjectPath([string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) { return $Value }
    if ([System.IO.Path]::IsPathRooted($Value)) { return $Value }
    return (Join-Path $ProjectRoot $Value)
}

$LLAMA_BIN    = Resolve-ProjectPath ($env:VAM_LLAMA_BIN    ?? "runtime/llama-cuda/llama-server.exe")
$MODEL_PATH   = Resolve-ProjectPath ($env:VAM_MODEL_PATH   ?? "models/Qwen3VL-4B-Thinking/Qwen3VL-4B-Thinking-Q4_K_M.gguf")
$MMPROJ_PATH  = Resolve-ProjectPath ($env:VAM_MMPROJ_PATH  ?? "models/Qwen3VL-4B-Thinking/mmproj-Qwen3VL-4B-Thinking-Q8_0.gguf")
$HOST         = $env:VAM_HOST         ?? "127.0.0.1"
$PORT         = $env:VAM_PORT         ?? 8081
$CTX          = $env:VAM_CTX          ?? 8192
$GPU_LAYERS   = $env:VAM_GPU_LAYERS   ?? 99

# После клона репозитория зависимости ещё не скачаны — подсказываем, что делать
foreach ($Required in @($LLAMA_BIN, $MODEL_PATH, $MMPROJ_PATH)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        Write-Host "Missing file: $Required" -ForegroundColor Red
        Write-Host "Run:  py -3 -X utf8 scripts\fetch_deps.py" -ForegroundColor Yellow
        exit 1
    }
}

Write-Host "Starting llama-server for Qwen3VL-4B-Thinking..." -ForegroundColor Green
Write-Host "Model:     $MODEL_PATH"
Write-Host "MMProj:    $MMPROJ_PATH"
Write-Host "Endpoint:  http://${HOST}:${PORT}"
Write-Host "Context:   $CTX"
Write-Host "GPU layers: $GPU_LAYERS"
Write-Host ""

& $LLAMA_BIN `
    --model $MODEL_PATH `
    --mmproj $MMPROJ_PATH `
    --host $HOST `
    --port $PORT `
    --ctx-size $CTX `
    -ngl $GPU_LAYERS `
    -fa on `
    --no-cache-prompt `
    --temp 0.3 `
    --top-p 0.9 `
    --repeat-penalty 1.15 `
    --batch-size 512 `
    -ctk q8_0 `
    -ctv q4_0 `
    --reasoning on `
    --reasoning-budget 256