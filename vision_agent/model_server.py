"""Автозапуск llama-server, single-flight lock, обработчики ошибок."""

import atexit
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from .config import get_config
from .errors import (
    BinaryMissingError,
    ModelFileMissingError,
    ModelMismatchError,
    PortBusyError,
    ServerLaunchError,
    ServerNotRunningError,
    StartupTimeoutError,
    UnsupportedFlagsError,
    VisionError,
)
from .llm_client import get_model_props, health_check, read_log_tail
from .state import load_server_state, save_server_state

_NEGATIVE_NUMBER = re.compile(r"^-\d")


class SingleFlightLock:
    """Гарантирует, что сервер поднимает только один поток.

    Остальные потоки ждут завершения текущего старта, а не запускают копию.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._in_progress = False

    def start(self) -> bool:
        """Попытаться взять старт на себя. False — старт уже кто-то выполняет."""
        with self._cond:
            if self._in_progress:
                return False
            self._in_progress = True
            return True

    def finish(self) -> None:
        """Отпустить старт и разбудить ожидающих."""
        with self._cond:
            self._in_progress = False
            self._cond.notify_all()

    def wait_for_idle(self, timeout: float) -> bool:
        """Дождаться, пока текущий старт завершится. True — дождался."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._in_progress, timeout=timeout)

    @property
    def in_progress(self) -> bool:
        with self._cond:
            return self._in_progress


_server_lock = SingleFlightLock()

# Состояние процесса в рамках текущей сессии агента
_server_state: dict = {
    "running": False,
    "pid": None,
    "mode": None,  # started_gpu | started_ram | health_only
    "start_time": None,
    "log_path": None,
}
_process: subprocess.Popen | None = None

# Ошибка последнего неудачного старта — чтобы ожидающие потоки увидели причину
_last_start_error: Exception | None = None


def _resolve_placeholders(value: str, cfg: dict) -> str:
    """Подставить <model_path>, <mmproj_path> и прочие плейсхолдеры в аргумент."""
    sl = cfg["server_launch"]
    mapping = {
        "<model_path>": str(sl.get("model_path", "")),
        "<mmproj_path>": str(sl.get("mmproj_path", "")),
        "<port>": str(sl.get("port", "")),
        "<host>": str(sl.get("host", "")),
        "<ctx>": str(sl.get("ctx", "")),
        "<llama_bin>": str(sl.get("llama_bin", "")),
    }
    for placeholder, real in mapping.items():
        value = value.replace(placeholder, real)
    return value


def _is_flag(token: str) -> bool:
    """Флаг начинается с «-» и не является отрицательным числом."""
    return token.startswith("-") and not _NEGATIVE_NUMBER.match(token)


def normalize_extra_args(extra_args: list, cfg: dict) -> list[str]:
    """Развернуть плейсхолдеры и выбросить флаги с пустым значением.

    Пустое значение нужно для передачи изображений через API, но конкретный флаг
    может быть не поддержан вашей сборкой llama.cpp — молча передавать его нельзя.
    """
    result: list[str] = []
    items = [str(a) for a in (extra_args or [])]
    i = 0
    while i < len(items):
        token = _resolve_placeholders(items[i], cfg).strip()
        if not _is_flag(token):
            i += 1
            continue

        nxt = _resolve_placeholders(items[i + 1], cfg).strip() if i + 1 < len(items) else None
        has_inline_value = "=" in token

        if not has_inline_value and nxt is not None and nxt != "" and not _is_flag(nxt):
            result.extend([token, nxt])
            i += 2
            continue

        # Флаг без значения: оставляем «голым», если значение не пустое, иначе отбрасываем
        if not has_inline_value and (nxt is None or nxt == ""):
            i += 2  # флаг и его (пустое) значение
            continue

        result.append(token)
        i += 1

    return result


def build_command(cfg: dict, gpu_layers: int | None = None) -> list[str]:
    """Собрать команду запуска llama-server из конфигурации."""
    sl = cfg["server_launch"]
    layers = sl.get("gpu_layers", 99) if gpu_layers is None else gpu_layers

    cmd = [
        str(sl["llama_bin"]),
        "--model", str(sl["model_path"]),
        "--host", str(sl.get("host", "127.0.0.1")),
        "--port", str(sl["port"]),
        "--ctx-size", str(sl.get("ctx", 8192)),
        "-ngl", str(layers),
    ]
    cmd.extend(normalize_extra_args(sl.get("extra_args", []), cfg))
    return cmd


def _check_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Занят ли порт кем-либо (в т.ч. нашим же прошлым сервером)."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(2)
        return s.connect_ex((host or "127.0.0.1", port)) == 0


def _validate_files(cfg: dict) -> None:
    """Проверить наличие бинарника llama-server и файлов модели."""
    sl = cfg["server_launch"]

    llama_bin = sl.get("llama_bin")
    if not llama_bin or not Path(llama_bin).exists():
        raise BinaryMissingError(llama_bin)

    model_path = sl.get("model_path")
    if not model_path or not Path(model_path).exists():
        raise ModelFileMissingError(str(model_path), "model")

    mmproj_path = sl.get("mmproj_path")
    if not mmproj_path or not Path(mmproj_path).exists():
        raise ModelFileMissingError(str(mmproj_path), "mmproj")


def _new_log_path() -> Path:
    """Создать путь для лога текущего запуска."""
    logs_dir = get_config()["state_dir"] / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir / f"llama-server-{time.strftime('%Y%m%d-%H%M%S')}.log"


# Критичные флаги и их длинные синонимы: сборка должна понимать хотя бы
# одну форму каждого, иначе запуск уйдёт в многосотсекундный таймаут.
_REQUIRED_FLAGS = {
    "--mmproj": [],
    "-ctk": ["--cache-type-k"],
    "-ctv": ["--cache-type-v"],
    "-ngl": [],
    "--reasoning-budget": [],
    "-fa": ["--flash-attn"],
}

_flags_cache: dict[str, set[str]] = {}


def detect_supported_flags(binary: str, use_cache: bool = True) -> set[str]:
    """Разобрать `llama-server --help` и вернуть множество понимаемых флагов.

    Результат кэшируется по пути бинарника: сборка не меняется на ходу.
    """
    if use_cache and binary in _flags_cache:
        return _flags_cache[binary]

    proc = subprocess.run(
        [binary, "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    help_text = (proc.stdout or "") + (proc.stderr or "")
    flags = set(re.findall(r"-{1,2}[a-zA-Z][\w-]*", help_text))
    _flags_cache[binary] = flags
    return flags


def verify_flags_support(cfg: dict) -> None:
    """Проверить, что сборка llama-server понимает флаги конфигурации.

    Критичный флаг считается поддержанным, если в --help есть его короткая
    или любая длинная форма. Отключается `server_launch.verify_flags: false`.
    """
    sl = cfg["server_launch"]
    if not sl.get("verify_flags", True):
        return

    llama_bin = sl.get("llama_bin")
    if not llama_bin:
        return

    try:
        supported = detect_supported_flags(llama_bin)
    except OSError:
        # Бинарник не читается — проверка невозможна, но и блокировать запуск
        # нечем: реальную ошибку здесь же вернёт _launch (binary_missing).
        return
    missing = [
        flag
        for flag, aliases in _REQUIRED_FLAGS.items()
        if flag not in supported and not any(a in supported for a in aliases)
    ]
    if missing:
        raise UnsupportedFlagsError(missing)



def _creation_flags(cfg: dict) -> int:
    """Флаги создания процесса (Windows)."""
    if os.name != "nt":
        return 0
    detach = cfg["server_launch"].get("detach_from_job", "auto")
    flags = 0
    if detach is True or (isinstance(detach, str) and detach.strip().lower() in ("auto", "true", "yes", "on", "1")):
        flags |= subprocess.CREATE_NEW_PROCESS_GROUP
    return flags


def _launch(cfg: dict, gpu_layers: int | None) -> dict:
    """Запустить процесс llama-server и дождаться готовности /health.

    Возвращает состояние сервера. Бросает ServerLaunchError, если процесс умер,
    или StartupTimeoutError, если не поднялся вовремя.
    """
    global _process

    sl = cfg["server_launch"]
    host = sl.get("host", "127.0.0.1")
    port = sl["port"]
    cmd = build_command(cfg, gpu_layers=gpu_layers)
    mode = "started_ram" if gpu_layers == 0 else "started_gpu"

    log_path = _new_log_path()

    _server_state["mode"] = mode
    _server_state["log_path"] = str(log_path)

    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    try:
        _process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=_creation_flags(cfg),
        )
    except FileNotFoundError as exc:
        log_file.close()
        raise BinaryMissingError(cmd[0]) from exc
    except OSError as exc:
        log_file.close()
        raise ServerLaunchError(-1, str(log_path), str(exc)) from exc
    else:
        log_file.close()

    _server_state["pid"] = _process.pid

    timeout = float(sl.get("startup_timeout_sec", 300))
    poll_interval = float(sl.get("health_poll_sec", 1.0))
    deadline = time.time() + timeout

    while time.time() < deadline:
        # Процесс умер — не ждём весь таймаут, а сразу читаем лог.
        if _process.poll() is not None:
            _server_state["running"] = False
            _server_state["pid"] = None
            raise ServerLaunchError(_process.returncode, str(log_path), read_log_tail(str(log_path)))

        if health_check(port, host=host, timeout=5.0):
            _server_state["running"] = True
            _server_state["start_time"] = time.time()
            save_server_state(_status_snapshot())
            return _status_snapshot()

        time.sleep(poll_interval)

    # Таймаут: гасим недоподнятый процесс, чтобы он не держал VRAM.
    _terminate_process()
    raise StartupTimeoutError(timeout, str(log_path), read_log_tail(str(log_path)))


def _status_snapshot() -> dict:
    """Снимок состояния для ответа и server_state.json."""
    return {
        "running": bool(_server_state.get("running")),
        "pid": _server_state.get("pid"),
        "mode": _server_state.get("mode"),
        "start_time": _server_state.get("start_time"),
        "log_path": _server_state.get("log_path"),
    }


def _verify_model(cfg: dict) -> None:
    """Проверить, что на порту работает именно нужная модель."""
    if not cfg["server_launch"].get("detect_model_mismatch", True):
        return

    expected = cfg.get("expected_substring", "")
    if not expected:
        return

    props = get_model_props(cfg["server_launch"]["port"], host=cfg["server_launch"].get("host", "127.0.0.1"))
    if not props:
        return

    actual_path = props.get("model_path") or ""
    model_name = props.get("model_alias") or props.get("model") or ""
    haystack = f"{actual_path} {model_name}".lower()
    if haystack.strip() and expected.lower() not in haystack:
        raise ModelMismatchError(expected, actual_path or model_name or None)


def ensure_server(cfg: dict | None = None) -> dict:
    """Гарантировать, что сервер доступен. Возвращает состояние."""
    global _last_start_error

    if cfg is None:
        cfg = get_config()

    sl = cfg["server_launch"]
    port = sl["port"]
    host = sl.get("host", "127.0.0.1")

    # Быстрый путь: сервер уже отвечает.
    if health_check(port, host=host):
        if not _server_state.get("running"):
            _server_state["running"] = True
            _server_state["mode"] = "health_only"
            _server_state["start_time"] = time.time()
            save_server_state(_status_snapshot())
        _verify_model(cfg)
        return _status_snapshot()

    if _server_state.get("running"):
        # Мы считали сервер запущенным, но /health не отвечает — считаем его мёртвым.
        _server_state["running"] = False
        _server_state["pid"] = None

    if not sl.get("auto_start", True):
        raise ServerNotRunningError()

    # Порт занят, но не отвечает как llama-server.
    if _check_port_in_use(port, host):
        raise PortBusyError(port)

    if not _server_lock.start():
        # Кто-то уже поднимает сервер — ждём его результат.
        timeout = float(sl.get("startup_timeout_sec", 300))
        if _server_lock.wait_for_idle(timeout + 30):
            if _last_start_error is not None:
                raise _last_start_error
            if health_check(port, host=host):
                _verify_model(cfg)
                return _status_snapshot()
        raise StartupTimeoutError(timeout, str(_server_state.get("log_path") or ""))

    try:
        _last_start_error = None
        # Проверяем файлы и флаги до single-flight: отсутствие модели или
        # неподдерживаемый флаг не чинится повтором.
        _validate_files(cfg)
        verify_flags_support(cfg)

        try:
            state = _launch(cfg, gpu_layers=None)
        except VisionError as gpu_error:
            if not sl.get("allow_ram_fallback", True):
                _last_start_error = gpu_error
                raise
            # GPU-старт не удался (например, OOM) — пробуем без выгрузки на GPU.
            time.sleep(1)
            try:
                state = _launch(cfg, gpu_layers=0)
            except VisionError as ram_error:
                _last_start_error = ram_error
                raise

        _verify_model(cfg)
        return state
    except Exception as exc:
        _last_start_error = exc
        raise
    finally:
        _server_lock.finish()


def get_status(cfg: dict | None = None) -> dict:
    """Диагностика без запуска сервера."""
    if cfg is None:
        cfg = get_config()

    sl = cfg["server_launch"]
    port = sl["port"]
    host = sl.get("host", "127.0.0.1")

    healthy = health_check(port, host=host)
    props = get_model_props(port, host=host) if healthy else None

    persisted = load_server_state() or {}
    mode = _server_state.get("mode") or (persisted.get("mode") if healthy else None)

    status = {
        "running": healthy or bool(_server_state.get("running")),
        "reachable": healthy,
        "port": port,
        "host": host,
        "pid": _server_state.get("pid") or (persisted.get("pid") if healthy else None),
        "mode": mode,
        "start_time": _server_state.get("start_time") or (persisted.get("start_time") if healthy else None),
        "log_path": _server_state.get("log_path") or persisted.get("log_path"),
        "model_expected": cfg.get("model_name"),
        "model_loaded": (props or {}).get("model_path"),
        "vision": (props or {}).get("modalities"),
        "auto_start": sl.get("auto_start", True),
        "config_path": cfg.get("_config_path"),
        "command": build_command(cfg) if sl.get("llama_bin") else [],
        "files": {
            "llama_bin": _file_ok(sl.get("llama_bin")),
            "model_path": _file_ok(sl.get("model_path")),
            "mmproj_path": _file_ok(sl.get("mmproj_path")),
        },
    }
    return status


def _file_ok(path: str | None) -> bool:
    return bool(path) and Path(path).exists()


def start_server(force_ram: bool = False, force_restart: bool = False) -> dict:
    """Явный старт или перезапуск сервера."""
    cfg = get_config()
    port = cfg["server_launch"]["port"]
    host = cfg["server_launch"].get("host", "127.0.0.1")

    if force_restart:
        stop_server()
        # Даём порту освободиться
        for _ in range(20):
            if not _check_port_in_use(port, host):
                break
            time.sleep(0.5)
    elif health_check(port, host=host):
        # Сервер уже отвечает — ensure_server обновит и проверит модель.
        return ensure_server(cfg)

    if force_ram:
        _validate_files(cfg)
        _server_lock.start()
        try:
            return _launch(cfg, gpu_layers=0)
        finally:
            _server_lock.finish()

    return ensure_server(cfg)


def _terminate_process() -> None:
    """Завершить запущенный нами процесс llama-server."""
    global _process

    proc = _process
    if proc is None:
        return
    if proc.poll() is not None:
        _process = None
        return

    try:
        proc.terminate()
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    except OSError:
        pass
    finally:
        _process = None


def stop_server() -> None:
    """Остановить сервер, запущенный нашим агентом."""
    _terminate_process()

    _server_state["running"] = False
    _server_state["pid"] = None
    _server_state["mode"] = None
    save_server_state(_status_snapshot())


def register_exit_handler() -> None:
    """Гасить сервер на выходе, если keep_alive_on_exit выключен."""
    cfg = get_config()
    if cfg["server_launch"].get("keep_alive_on_exit", True):
        return
    atexit.register(stop_server)

