#!/usr/bin/env python3
"""Проверка конфигурации для setup.bat и check.bat.

Показывает, что агент увидел в config.yaml, и какие файлы на месте.
Работает и без запущенной модели: сервер не поднимает.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_agent.config import get_config, get_generation_params  # noqa: E402
from vision_agent.model_server import build_command, get_status  # noqa: E402


def _mark(path: str | None) -> str:
    if not path:
        return "НЕ УКАЗАН"
    return "найден" if Path(path).exists() else "НЕ НАЙДЕН"


def main() -> int:
    if "--status" in sys.argv:
        print(json.dumps(get_status(), ensure_ascii=False, indent=2))
        return 0

    cfg = get_config()
    sl = cfg["server_launch"]
    gen = get_generation_params(cfg)

    print(f"   порт            : {sl['port']}  (авто-старт: {sl.get('auto_start')})")
    print(f"   контекст        : {sl['ctx']}")
    print(f"   разрешение      : {cfg['max_dimension']}px, JPEG q{cfg['jpeg_quality']}")
    print(
        f"   бюджет мышления : "
        f"{cfg['degeneration_ngram_size']}-граммы, порог {cfg['degeneration_threshold']}"
    )
    print(
        f"   сэмплирование   : temp={gen['temperature']} "
        f"top_p={gen['top_p']} repeat={gen['repeat_penalty']}"
    )
    print(f"   n_predict       : {cfg['n_predict']}")
    print(f"   состояние       : {cfg['state_dir']}")
    print()
    print(f"   llama-server    : {_mark(sl.get('llama_bin'))}")
    print(f"   модель          : {_mark(sl.get('model_path'))}")
    print(f"   mmproj          : {_mark(sl.get('mmproj_path'))}")
    print()
    print("   команда запуска :")
    for arg in build_command(cfg):
        print(f"     {arg}")

    missing = [
        name
        for name, path in (
            ("llama-server", sl.get("llama_bin")),
            ("модель", sl.get("model_path")),
            ("mmproj", sl.get("mmproj_path")),
        )
        if not path or not Path(path).exists()
    ]
    if missing:
        print()
        print("   НЕ НАЙДЕНО: " + ", ".join(missing))
        print("   Проверьте пути в config.yaml или задайте VAM_* переменные.")
        return 1

    print()
    print("   Всё на месте. Можно запускать run_mcp.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
