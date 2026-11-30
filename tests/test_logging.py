"""Unit tests for centralized logging utilities."""

from __future__ import annotations

import logging
from pathlib import Path

from churn_pipeline.logging_utils import setup_logging


def test_setup_logging_avoids_duplicate_handlers(tmp_path: Path) -> None:
    """Repeated setup_logging calls must not attach duplicate handlers."""
    log_file = tmp_path / "logs" / "app.log"
    logger_name = "churn_pipeline.test_dedup"

    logger1 = setup_logging(name=logger_name, level="INFO", log_file=log_file)
    logger2 = setup_logging(name=logger_name, level="INFO", log_file=log_file)

    assert logger1 is logger2
    assert len(logger1.handlers) == 2

    # Clean up file handler before pytest cleans up tmp_path on Windows
    for handler in list(logger1.handlers):
        handler.close()
        logger1.removeHandler(handler)


def test_logging_writes_to_file_and_redacts_sensitive_fields(tmp_path: Path) -> None:
    """Log records must write to disk while redacting customer identifiers."""
    log_file = tmp_path / "logs" / "redaction.log"
    logger_name = "churn_pipeline.test_redact"
    logger = setup_logging(name=logger_name, level=logging.INFO, log_file=log_file)

    logger.info("Processing record customerID=7590-VHVEG email=user@example.com status=ok")

    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    content = log_file.read_text(encoding="utf-8")
    assert "7590-VHVEG" not in content
    assert "user@example.com" not in content
    assert "customerID=[REDACTED]" in content
    assert "email=[REDACTED]" in content
    assert "status=ok" in content
