"""Тесты авто-старта, сборки команды и обработчиков ошибок model_server."""

import threading
import time
from pathlib import Path

import pytest

from vision_agent import model_server as ms
from vision_agent.errors import (
    BinaryMissingError,
    ModelFileMissingError,
    ModelMismatchError,
    PortBusyError,
    ServerLaunchError,
    ServerNotRunningError,
    StartupTimeoutError,
)
from vision_agent.model_server import (
    SingleFlightLock,
    build_command,
    ensure_server,
    get_status,
    normalize_extra_args,
)

MINIMAL_CFG = {
    "server_launch": {
        "llama_bin": r"C:\llama\llama-server.exe",
        "model_path": r"C:\models\Qwen3VL.gguf",
        "mmproj_path": r"C:\models\mmproj-Qwen3VL.gguf",
        "host": "127.0.0.1",
        "port": 8081,
        "ctx": 8192,
        "gpu_layers": 99,
        "auto_start": True,
        "allow_ram_fallback": False,
        "startup_timeout_sec": 1.0,
        "health_poll_sec": 0.05,
        "extra_args": ["-fa", "on", "--mmproj", "<mmproj_path>"],
    },
    "expected_substring": "Qwen3VL",
    "model_name": "Qwen3VL-4B-Thinking-Q4_K_M",
    "state_dir": Path("."),
}


class TestCommandBuilding:
    def test_base_arguments_present(self):
        cmd = build_command(MINIMAL_CFG)

        assert cmd[0] == r"C:\llama\llama-server.exe"
        assert cmd[cmd.index("--model") + 1] == r"C:\models\Qwen3VL.gguf"
        assert cmd[cmd.index("--port") + 1] == "8081"
        assert cmd[cmd.index("--ctx-size") + 1] == "8192"
        assert cmd[cmd.index("-ngl") + 1] == "99"

    def test_mmproj_placeholder_substituted(self):
        cmd = build_command(MINIMAL_CFG)

        assert cmd[cmd.index("--mmproj") + 1] == r"C:\models\mmproj-Qwen3VL.gguf"

    def test_model_placeholder_substituted(self):
        cfg = {
            "server_launch": {
                **MINIMAL_CFG["server_launch"],
                "extra_args": ["--no-cache-prompt", "--alias", "<model_path>"],
            }
        }

        cmd = build_command(cfg)

        assert cmd[cmd.index("--alias") + 1] == r"C:\models\Qwen3VL.gguf"

    def test_empty_valued_args_are_dropped(self):
        """Флаг с пустым значением (устаревший --image "") не должен ломать запуск."""
        cfg = {
            "server_launch": {
                **MINIMAL_CFG["server_launch"],
                "extra_args": ["--image", "", "-fa", "on", "--no-cache-prompt"],
            }
        }

        cmd = build_command(cfg)

        assert "--image" not in cmd
        assert "" not in cmd
        assert "-fa" in cmd and "on" in cmd

    def test_bare_flag_at_end_of_list_is_dropped(self):
        cfg = {"server_launch": {**MINIMAL_CFG["server_launch"], "extra_args": ["--mmproj"]}}

        assert "--mmproj" not in build_command(cfg)

    def test_negative_numbers_are_values_not_flags(self):
        cfg = {"server_launch": {**MINIMAL_CFG["server_launch"], "extra_args": ["--threads", "-1"]}}

        cmd = build_command(cfg)

        assert cmd[cmd.index("--threads") + 1] == "-1"

    def test_inline_value_syntax(self):
        cfg = {"server_launch": {**MINIMAL_CFG["server_launch"], "extra_args": ["--temp=0.7"]}}

        assert "--temp=0.7" in build_command(cfg)

    def test_gpu_layers_overridden_for_ram(self):
        cmd = build_command(MINIMAL_CFG, gpu_layers=0)

        assert cmd[cmd.index("-ngl") + 1] == "0"

    def test_normalize_drops_empty_values(self):
        assert normalize_extra_args(["--a", "", "--b", "1"], MINIMAL_CFG) == ["--b", "1"]

    def test_normalize_handles_empty_list(self):
        assert normalize_extra_args([], MINIMAL_CFG) == []


class TestFileValidation:
    def test_missing_binary(self, tmp_path):
        cfg = {
            "server_launch": {
                **MINIMAL_CFG["server_launch"],
                "llama_bin": str(tmp_path / "нет.exe"),
            }
        }

        with pytest.raises(BinaryMissingError) as exc:
            ms._validate_files(cfg)

        assert exc.value.code == "binary_missing"

    def test_missing_model_file(self, tmp_path):
        binary = tmp_path / "llama-server.exe"
        binary.write_text("x")
        cfg = {
            "server_launch": {
                **MINIMAL_CFG["server_launch"],
                "llama_bin": str(binary),
                "model_path": str(tmp_path / "нет.gguf"),
            }
        }

        with pytest.raises(ModelFileMissingError) as exc:
            ms._validate_files(cfg)

        assert exc.value.code == "model_file_missing"

    def test_missing_mmproj(self, tmp_path):
        binary = tmp_path / "llama-server.exe"
        binary.write_text("x")
        model = tmp_path / "model.gguf"
        model.write_text("x")
        cfg = {
            "server_launch": {
                **MINIMAL_CFG["server_launch"],
                "llama_bin": str(binary),
                "model_path": str(model),
                "mmproj_path": str(tmp_path / "нет-mmproj.gguf"),
            }
        }

        with pytest.raises(ModelFileMissingError) as exc:
            ms._validate_files(cfg)

        assert exc.value.code == "mmproj_missing"


class TestEnsureServer:
    def test_fast_path_when_healthy(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: True)
        monkeypatch.setattr(ms, "_verify_model", lambda cfg: None)

        result = ensure_server(MINIMAL_CFG)

        assert result["running"] is True
        assert result["mode"] == "health_only"

    def test_raises_server_not_running_without_auto_start(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_check_port_in_use", lambda *a, **k: False)
        cfg = {**MINIMAL_CFG, "server_launch": {**MINIMAL_CFG["server_launch"], "auto_start": False}}

        with pytest.raises(ServerNotRunningError) as exc:
            ensure_server(cfg)

        assert exc.value.code == "server_not_running"

    def test_raises_port_busy(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_check_port_in_use", lambda *a, **k: True)

        with pytest.raises(PortBusyError) as exc:
            ensure_server(MINIMAL_CFG)

        assert exc.value.code == "port_busy"
        assert exc.value.details["port"] == 8081

    def test_model_mismatch_detected(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: True)
        monkeypatch.setattr(ms, "get_model_props", lambda *a, **k: {"model_path": "I:/models/Bonsai-8B-Q1.gguf"})

        with pytest.raises(ModelMismatchError) as exc:
            ensure_server(MINIMAL_CFG)

        assert exc.value.code == "model_mismatch"
        assert "Bonsai" in exc.value.details["actual"]

    def test_model_match_passes(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: True)
        monkeypatch.setattr(
            ms, "get_model_props", lambda *a, **k: {"model_path": "I:/models/Qwen3VL-4B.gguf"}
        )

        assert ensure_server(MINIMAL_CFG)["running"] is True

    def test_missing_files_not_retried_as_ram_fallback(self, monkeypatch, tmp_path):
        """Отсутствие модели не чинится повтором в RAM — ошибка должна выйти сразу."""
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_check_port_in_use", lambda *a, **k: False)
        launch_calls = []
        monkeypatch.setattr(ms, "_launch", lambda cfg, gpu_layers=None: launch_calls.append(gpu_layers))
        cfg = {
            **MINIMAL_CFG,
            "server_launch": {
                **MINIMAL_CFG["server_launch"],
                "allow_ram_fallback": True,
                "llama_bin": str(tmp_path / "нет.exe"),
            },
        }

        with pytest.raises(BinaryMissingError):
            ensure_server(cfg)

        assert launch_calls == []


class TestLaunch:
    def test_fails_fast_when_process_dies(self, monkeypatch, tmp_path):
        """Упавший процесс не должен блокировать вызов на весь таймаут."""

        class DeadProcess:
            pid = 4242
            returncode = 1

            def __init__(self, *a, **k):
                pass

            def poll(self):
                return 1

        monkeypatch.setattr(ms.subprocess, "Popen", DeadProcess)
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_new_log_path", lambda: tmp_path / "server.log")
        monkeypatch.setattr(ms, "read_log_tail", lambda *a, **k: "error: invalid argument --foo")
        cfg = {**MINIMAL_CFG, "state_dir": tmp_path}

        started = time.time()
        with pytest.raises(ServerLaunchError) as exc:
            ms._launch(cfg, gpu_layers=None)
        elapsed = time.time() - started

        assert exc.value.code == "server_launch_failed"
        assert exc.value.details["returncode"] == 1
        assert "invalid argument" in exc.value.details["log_tail"]
        assert elapsed < 1.0

    def test_waits_for_health_then_marks_running(self, monkeypatch, tmp_path):
        calls = {"n": 0}

        class AliveProcess:
            pid = 5150

            def __init__(self, *a, **k):
                pass

            def poll(self):
                return None

        def health(*a, **k):
            calls["n"] += 1
            return calls["n"] >= 3

        monkeypatch.setattr(ms.subprocess, "Popen", AliveProcess)
        monkeypatch.setattr(ms, "health_check", health)
        monkeypatch.setattr(ms, "_new_log_path", lambda: tmp_path / "server.log")
        cfg = {**MINIMAL_CFG, "state_dir": tmp_path}

        state = ms._launch(cfg, gpu_layers=None)

        assert state["running"] is True
        assert state["mode"] == "started_gpu"
        assert state["pid"] == 5150

    def test_startup_timeout_kills_process(self, monkeypatch, tmp_path):
        killed = {"value": False}

        class StuckProcess:
            pid = 6161

            def __init__(self, *a, **k):
                pass

            def poll(self):
                return None

            def terminate(self):
                killed["value"] = True

            def wait(self, timeout=None):
                return 0

        monkeypatch.setattr(ms.subprocess, "Popen", StuckProcess)
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_new_log_path", lambda: tmp_path / "server.log")
        cfg = {**MINIMAL_CFG, "state_dir": tmp_path}

        with pytest.raises(StartupTimeoutError) as exc:
            ms._launch(cfg, gpu_layers=None)

        assert exc.value.code == "startup_timeout"
        assert killed["value"] is True
        assert exc.value.details["log_path"].endswith("server.log")


class TestRamFallback:
    def test_gpu_failure_falls_back_to_ram(self, monkeypatch, tmp_path):
        attempts = []

        def fake_launch(cfg, gpu_layers=None):
            attempts.append(gpu_layers)
            if gpu_layers != 0:
                raise ServerLaunchError(1)
            return {"running": True, "mode": "started_ram", "pid": 1, "start_time": 0, "log_path": None}

        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_check_port_in_use", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_validate_files", lambda cfg: None)
        monkeypatch.setattr(ms, "_launch", fake_launch)
        monkeypatch.setattr(ms, "_verify_model", lambda cfg: None)
        monkeypatch.setattr(ms.time, "sleep", lambda s: None)
        cfg = {
            **MINIMAL_CFG,
            "server_launch": {**MINIMAL_CFG["server_launch"], "allow_ram_fallback": True},
        }

        result = ensure_server(cfg)

        assert attempts == [None, 0]
        assert result["mode"] == "started_ram"

    def test_no_fallback_when_disabled(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_check_port_in_use", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_validate_files", lambda cfg: None)
        monkeypatch.setattr(
            ms, "_launch", lambda cfg, gpu_layers=None: (_ for _ in ()).throw(ServerLaunchError(1))
        )
        cfg = {
            **MINIMAL_CFG,
            "server_launch": {**MINIMAL_CFG["server_launch"], "allow_ram_fallback": False},
        }

        with pytest.raises(ServerLaunchError):
            ensure_server(cfg)


class TestSingleFlightLock:
    def test_only_one_holder(self):
        lock = SingleFlightLock()

        assert lock.start() is True
        assert lock.start() is False
        lock.finish()
        assert lock.start() is True
        lock.finish()

    def test_waiter_is_released_on_finish(self):
        lock = SingleFlightLock()
        lock.start()
        released = threading.Event()

        def waiter():
            lock.wait_for_idle(timeout=5.0)
            released.set()

        thread = threading.Thread(target=waiter)
        thread.start()
        time.sleep(0.1)

        assert not released.is_set()
        lock.finish()
        assert released.wait(timeout=5.0)
        thread.join()

    def test_waiter_receives_error_from_holder(self, monkeypatch):
        """Параллельный вызов не поднимает второй сервер, а видит ту же ошибку."""
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_check_port_in_use", lambda *a, **k: False)
        monkeypatch.setattr(ms, "_validate_files", lambda cfg: None)
        monkeypatch.setattr(ms.time, "sleep", lambda s: None)

        def slow_fail(cfg, gpu_layers=None):
            time.sleep(0.3)
            raise ServerLaunchError(7)

        monkeypatch.setattr(ms, "_launch", slow_fail)
        cfg = {
            **MINIMAL_CFG,
            "server_launch": {**MINIMAL_CFG["server_launch"], "allow_ram_fallback": False},
        }

        results = []
        threads = [
            threading.Thread(target=lambda: results.append(_capture(cfg)))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        assert len(results) == 4
        assert all(code == "server_launch_failed" for code in results)


def _capture(cfg):
    from vision_agent.errors import VisionError

    try:
        ensure_server(cfg)
    except VisionError as exc:
        return exc.code
    return "ok"


class TestStatus:
    def test_status_when_down(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "get_model_props", lambda *a, **k: None)
        monkeypatch.setattr(ms, "load_server_state", lambda: None)

        status = get_status(MINIMAL_CFG)

        assert status["running"] is False
        assert status["reachable"] is False
        assert status["port"] == 8081
        assert status["model_expected"] == "Qwen3VL-4B-Thinking-Q4_K_M"

    def test_status_when_up(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: True)
        monkeypatch.setattr(
            ms,
            "get_model_props",
            lambda *a, **k: {"model_path": "I:/models/Qwen3VL.gguf", "modalities": ["vision", "text"]},
        )
        monkeypatch.setattr(ms, "load_server_state", lambda: None)

        status = get_status(MINIMAL_CFG)

        assert status["running"] is True
        assert status["reachable"] is True
        assert status["model_loaded"] == "I:/models/Qwen3VL.gguf"
        assert status["vision"] == ["vision", "text"]

    def test_status_reports_resolved_command(self, monkeypatch):
        monkeypatch.setattr(ms, "health_check", lambda *a, **k: False)
        monkeypatch.setattr(ms, "load_server_state", lambda: None)

        status = get_status(MINIMAL_CFG)

        assert status["command"][0].endswith("llama-server.exe")
        assert "--mmproj" in status["command"]
