"""
Logging configuration using Loguru.
Call setup_logging() once at application startup.
"""

import sys
import os
from loguru import logger


def setup_logging(log_level: str = "INFO") -> None:
    """Configure structured logging for the application."""
    logger.remove()  # Remove default handler

    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    # Console logging
    logger.add(
        sys.stderr,
        format=log_format,
        level=log_level,
        colorize=True,
    )

    # File logging (rotated daily, kept 7 days)
    os.makedirs("logs", exist_ok=True)
    logger.add(
        "logs/app_{time:YYYY-MM-DD}.log",
        format=log_format,
        level="DEBUG",
        rotation="00:00",
        retention="7 days",
        compression="gz",
    )

    logger.info(f"Logging configured at level: {log_level}")


# Initialize with default level on import
_log_level = os.getenv("LOG_LEVEL", "INFO")
setup_logging(_log_level)
