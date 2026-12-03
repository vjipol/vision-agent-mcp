"""Кастомные типы ошибок для Vision Agent MCP."""


class VisionError(Exception):
    """Базовая ошибка vision-агента."""

    def __init__(self, message: str, code: str = "vision_error", details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


class ServerError(VisionError):
    """Ошибка llama-server."""

    pass


class BinaryMissingError(ServerError):
    """Не найден исполняемый файл llama-server."""

    def __init__(self, path: str | None = None):
        super().__init__(
            message="llama-server binary not found" + (f" at {path}" if path else ""),
            code="binary_missing",
            details={"path": path} if path else {},
        )


class PortBusyError(ServerError):
    """Порт занят другим процессом."""

    def __init__(self, port: int, hint: str | None = None):
        message = f"Port {port} is already in use by another process"
        if hint:
            message += f": {hint}"
        super().__init__(
            message=message,
            code="port_busy",
            details={"port": port, "hint": hint or f"Освободите порт {port} или задайте VAM_PORT"},
        )


class ModelMismatchError(ServerError):
    """llama-server запущен с другой моделью."""

    def __init__(self, expected: str, actual: str | None = None):
        super().__init__(
            message=f"Model mismatch: expected {expected}" + (f", got {actual}" if actual else ""),
            code="model_mismatch",
            details={
                "expected": expected,
                "actual": actual,
                "hint": "Вызовите start_server(force_restart=true)",
            },
        )


class ModelFileMissingError(VisionError):
    """Не найден файл модели или mmproj."""

    def __init__(self, path: str, file_type: str = "model"):
        super().__init__(
            message=f"{file_type} file not found: {path}",
            code="model_file_missing" if file_type == "model" else "mmproj_missing",
            details={"path": path, "file_type": file_type},
        )


class ServerNotRunningError(VisionError):
    """Сервер не запущен и авто-старт отключён."""

    def __init__(self):
        super().__init__(
            message="Server is not running and auto-start is disabled",
            code="server_not_running",
            details={"hint": "Запустите start_server() или задайте VAM_AUTO_START=1"},
        )


class StartupTimeoutError(ServerError):
    """Превышено время ожидания запуска сервера."""

    def __init__(self, timeout: float, log_path: str | None = None, log_tail: str | None = None):
        details: dict = {"timeout": timeout}
        if log_path:
            details["log_path"] = log_path
        if log_tail:
            details["log_tail"] = log_tail
        super().__init__(
            message=f"Server startup timed out after {timeout:.0f} seconds",
            code="startup_timeout",
            details=details,
        )


class ServerLaunchError(ServerError):
    """Процесс llama-server завершился сразу после запуска."""

    def __init__(self, returncode: int, log_path: str | None = None, log_tail: str | None = None):
        details: dict = {"returncode": returncode}
        if log_path:
            details["log_path"] = log_path
        if log_tail:
            details["log_tail"] = log_tail
        super().__init__(
            message=f"llama-server exited immediately with code {returncode}",
            code="server_launch_failed",
            details=details,
        )


class ImageReadError(VisionError):
    """Ошибка чтения изображения."""

    def __init__(self, path: str, reason: str | None = None):
        super().__init__(
            message=f"Failed to read image: {path}" + (f" ({reason})" if reason else ""),
            code="image_read_error",
            details={"path": path},
        )


class DegenerationDetectedError(VisionError):
    """Обнаружено вырождение генерации."""

    def __init__(self, repetition_ratio: float):
        super().__init__(
            message=f"Degeneration detected: {repetition_ratio:.2%} token repetition",
            code="degeneration_detected",
            details={"repetition_ratio": repetition_ratio},
        )


class EmptyResponseError(VisionError):
    """Получен пустой или слишком короткий ответ."""

    def __init__(self, token_count: int | None = None):
        msg = "Empty response from model"
        if token_count is not None:
            msg += f" ({token_count} tokens)"
        super().__init__(
            message=msg,
            code="empty_response",
            details={"token_count": token_count},
        )


class UnsupportedFlagsError(ServerError):
    """Сборка llama-server не поддерживает критичные флаги конфигурации."""

    def __init__(self, missing: list[str]):
        super().__init__(
            message="llama-server build does not support flags: " + ", ".join(missing),
            code="unsupported_flags",
            details={"missing": missing},
        )
