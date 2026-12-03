#!/usr/bin/env bash
# Ручной запуск llama-server для vision-модели Qwen3VL-4B-Thinking (POSIX).
# Обычно в этом нет необходимости: MCP поднимает сервер сам при первом
# обращении к модели. Пути переопределяются переменными VAM_*.
set -euo pipefail

cd "$(dirname "$0")/.."

LLAMA_BIN="${VAM_LLAMA_BIN:-/usr/local/bin/llama-server}"
MODEL_PATH="${VAM_MODEL_PATH:-/opt/models/Qwen3VL-4B-Thinking-Q4_K_M.gguf}"
MMPROJ_PATH="${VAM_MMPROJ_PATH:-/opt/models/mmproj-Qwen3VL-4B-Thinking-Q8_0.gguf}"
HOST="${VAM_HOST:-127.0.0.1}"
PORT="${VAM_PORT:-8081}"
CTX="${VAM_CTX:-8192}"
GPU_LAYERS="${VAM_GPU_LAYERS:-99}"

echo "Starting llama-server for Qwen3VL-4B-Thinking..."
echo "Model:     $MODEL_PATH"
echo "MMProj:    $MMPROJ_PATH"
echo "Endpoint:  http://${HOST}:${PORT}"
echo

exec "$LLAMA_BIN" \
    --model "$MODEL_PATH" \
    --mmproj "$MMPROJ_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --ctx-size "$CTX" \
    -ngl "$GPU_LAYERS" \
    -fa on \
    --no-cache-prompt \
    --temp 0.3 \
    --top-p 0.9 \
    --repeat-penalty 1.15 \
    --batch-size 512 \
    -ctk q8_0 \
    -ctv q4_0 \
    --reasoning on \
    --reasoning-budget 256
