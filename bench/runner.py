"""Раннер бенчмарка: матрица конфигураций × тестовые случаи, результаты в JSONL.

Параметры делятся на две группы:
  * меняемые на лету (VAM_*) — качество картинки, бюджет токенов, сэмплирование;
    перезапуск сервера не нужен;
  * требующие перезапуска — размер контекста, бюджет рассуждений, тип KV-кэша.

Замер идёт через оркестратор в том же процессе: MCP-слой уже покрыт тестами,
а лишние ~2 с на прогон исказили бы именно ту метрику, которую мы измеряем.
"""

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


# --- Мониторинг VRAM ---

def vram_used_mb() -> int:
    """Занятая видеопамять в МБ (Windows), 0 если недоступно."""
    if platform.system() != "Windows":
        return 0
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError):
        return 0


# --- Конфигурация эксперимента ---

@dataclass
class Variant:
    """Один вариант конфигурации для замера."""

    name: str
    env: dict[str, str] = field(default_factory=dict)
    launch_args: list[str] = field(default_factory=list)
    # Значения из config.yaml, которые временно заменяем при перезапуске
    launch_overrides: dict[str, object] = field(default_factory=dict)
    note: str = ""


@dataclass
class Measurement:
    variant: str
    case: str
    score: float
    hits: int
    total: int
    wall_sec: float
    prompt_tokens: int
    completion_tokens: int
    prompt_tps: float
    gen_tps: float
    cache_hit: bool
    retries: int
    final_fallback: bool
    load_sec: float
    vram_mb: int
    detail: dict
    error: str = ""


# --- Управление сервером ---

def kill_server() -> None:
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    else:
        subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)

    for _ in range(30):
        try:
            requests.get("http://127.0.0.1:8081/health", timeout=1)
            time.sleep(1)
        except requests.RequestException:
            return
    time.sleep(2)


def server_is_up(port: int = 8081) -> bool:
    import requests

    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=3).status_code == 200
    except requests.RequestException:
        return False


def start_server(overrides: dict | None = None) -> tuple[float, int]:
    """Запустить llama-server с указанными заменами конфигурации.

    Возвращает (время_загрузки_сек, vram_после_загрузки_мб).
    """
    from vision_agent.config import get_config, reset_config
    from vision_agent.model_server import build_command

    os.environ.pop("VAM_STATE_DIR", None)
    for key in list(os.environ):
        if key.startswith("VAM_"):
            os.environ.pop(key)
    reset_config()

    cfg = get_config()
    if overrides:
        cfg["server_launch"].update(overrides)
        cfg.update({k: v for k, v in overrides.items() if k not in cfg["server_launch"]})

    cmd = build_command(cfg)
    log_dir = Path(cfg["state_dir"]) / "bench-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"server-{int(time.time())}.log"

    started = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

    port = cfg["server_launch"]["port"]
    timeout = float(cfg["server_launch"].get("startup_timeout_sec", 300))

    while time.time() - started < timeout:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"llama-server упал (код {proc.returncode}):\n{tail}")
        if server_is_up(port):
            time.sleep(2)  # дать прогреться аллокаторам перед замером VRAM
            return time.time() - started, vram_used_mb()
        time.sleep(1.5)

    raise RuntimeError(f"llama-server не поднялся за {timeout:.0f} с. Лог: {log_path}")


# --- Выполнение ---

def apply_env(env: dict[str, str]) -> None:
    """Установить переменные окружения и сбросить кэш конфигурации."""
    from vision_agent import config as config_module

    for key in list(os.environ):
        if key.startswith("VAM_"):
            os.environ.pop(key)
    os.environ.update(env)
    config_module.reset_config()


def run_variant(
    variant: Variant,
    cases: list,
    images: dict[str, Path],
    state_dir: Path,
    repeats: int = 1,
) -> list[Measurement]:
    """Прогнать все случаи для одного варианта конфигурации."""
    from vision_agent import orchestrator

    load_sec = 0.0
    vram = 0

    if variant.launch_overrides or variant.launch_args:
        kill_server()
        overrides = dict(variant.launch_overrides)
        overrides["extra_args"] = list(
            overrides.get("extra_args")
            or _base_extra_args()
        ) + variant.launch_args
        load_sec, vram = start_server(overrides)
    elif not server_is_up():
        load_sec, vram = start_server()

    apply_env(variant.env)
    os.environ["VAM_STATE_DIR"] = str(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    measurements = []
    for case in cases:
        image = images[case.image_key]
        # Свой каталог кэша на случай: общий очищался бы перед каждым прогоном
        # и затирал ответы предыдущих случаёв, нужные для пересчёта метрик.
        case_state = state_dir / case.name
        for run_index in range(repeats):
            # Сброс кэша: иначе повтор измеряет чтение диска, а не модель.
            _clear_cache(case_state)

            started = time.time()
            try:
                result = orchestrator.process_image(
                    str(image), case.tool, description=case.query
                )
                elapsed = time.time() - started
                scored = case.scorer(result.get("content", ""), result)
                measurements.append(
                    Measurement(
                        variant=variant.name,
                        case=case.name,
                        score=scored["score"],
                        hits=scored["hits"],
                        total=scored["total"],
                        wall_sec=round(elapsed, 2),
                        prompt_tokens=result.get("total_prompt_tokens", 0),
                        completion_tokens=result.get("total_completion_tokens", 0),
                        prompt_tps=result.get("prompt_tps", 0.0),
                        gen_tps=result.get("gen_tps", 0.0),
                        cache_hit=result.get("cache_hit", False),
                        retries=result.get("degenerate_retries", 0),
                        final_fallback=result.get("final_fallback", False),
                        load_sec=round(load_sec, 1),
                        vram_mb=vram,
                        detail=scored.get("detail", {}),
                    )
                )
                status = f"score={scored['score']:.2f} {elapsed:.1f}s"
            except Exception as exc:  # noqa: BLE001 — замер не должен падать
                elapsed = time.time() - started
                code = getattr(exc, "code", type(exc).__name__)
                measurements.append(
                    Measurement(
                        variant=variant.name,
                        case=case.name,
                        score=0.0, hits=0, total=len(case.expected),
                        wall_sec=round(elapsed, 2),
                        prompt_tokens=0, completion_tokens=0,
                        prompt_tps=0.0, gen_tps=0.0,
                        cache_hit=False, retries=0, final_fallback=False,
                        load_sec=round(load_sec, 1), vram_mb=vram,
                        detail={}, error=f"{code}: {getattr(exc, 'message', str(exc))}"[:300],
                    )
                )
                status = f"ОШИБКА {code} {elapsed:.1f}s"

            print(f"    {case.name:20s} {status}", flush=True)
            del run_index
    return measurements


def _base_extra_args() -> list:
    from vision_agent.config import get_config

    return list(get_config()["server_launch"].get("extra_args", []))


def _clear_cache(state_dir: Path) -> None:
    cache = state_dir / "cache"
    if cache.exists():
        for path in cache.glob("*.json"):
            path.unlink()


def save(measurements: list[Measurement], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for m in measurements:
            f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")


def read_all(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

