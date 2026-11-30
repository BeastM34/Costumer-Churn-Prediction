"""Centralized logging utilities with PII redaction and duplicate-handler protection."""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Matches common sensitive key=value patterns (e.g., customerID=7590-VHVEG) to avoid
# accidentally persisting raw customer identifiers or contact details in logs.
_SENSITIVE_PATTERN = re.compile(
    r"(?i)\b(customer_?id|email|phone(?:_number)?|ssn|token|api_?key)\s*[:=]\s*([^\s,;]+)"
)


class SensitiveDataFilter(logging.Filter):
    """Mask sensitive customer identifiers or secrets before emitting log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize formatted message text while keeping the record active."""
        message = record.getMessage()
        sanitized = _SENSITIVE_PATTERN.sub(r"\1=[REDACTED]", message)
        if sanitized != message:
            record.msg = sanitized
            record.args = ()
        return True


def _resolve_log_level(level: int | str) -> int:
    """Convert string or integer log levels into standard logging integers."""
    if isinstance(level, int):
        return level
    normalized = level.strip().upper()
    resolved = logging.getLevelName(normalized)
    if not isinstance(resolved, int):
        raise ValueError(f"Invalid log level: {level}")
    return resolved


def setup_logging(
    name: str = "churn_pipeline",
    level: int | str = logging.INFO,
    log_file: Path | str | None = None,
) -> logging.Logger:
    """Configure and return a logger with console and optional file handlers.

    Calling this function multiple times with the same logger name and destination
    will not attach duplicate handlers.

    Args:
        name: Logger name.
        level: Logging threshold (e.g., `logging.INFO` or `"INFO"`).
        log_file: Optional file path for persistent log output.

    Returns:
        Configured `logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    numeric_level = _resolve_log_level(level)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
    sensitive_filter = SensitiveDataFilter()

    has_console_handler = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_console_handler:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        console_handler.addFilter(sensitive_filter)
        logger.addHandler(console_handler)

    if log_file is not None:
        resolved_log_path = Path(log_file).resolve()
        resolved_log_path.parent.mkdir(parents=True, exist_ok=True)
        has_file_handler = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == resolved_log_path
            for handler in logger.handlers
        )
        if not has_file_handler:
            file_handler = logging.FileHandler(resolved_log_path, encoding="utf-8")
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(sensitive_filter)
            logger.addHandler(file_handler)

    return logger
