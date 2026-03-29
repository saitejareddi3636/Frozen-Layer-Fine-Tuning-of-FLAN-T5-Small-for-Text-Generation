"""Logging setup."""

from __future__ import annotations

import logging
import sys


def setup_logging(level: int = logging.INFO, name: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name or __name__.split(".", maxsplit=1)[0])
    if logger.handlers:
        logger.setLevel(level)
        return logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    return logger
