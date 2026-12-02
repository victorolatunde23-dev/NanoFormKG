"""Small shared helpers: optional imports, logging, JSON I/O."""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any


class MissingDependencyError(ImportError):
    """Raised when an optional heavy dependency is needed but not installed."""


def optional_import(module: str, extra: str | None = None) -> Any:
    """Import ``module`` lazily, raising a helpful error naming the pip extra if missing."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - message path
        hint = f" Install with: pip install 'nanoformkg[{extra}]'" if extra else ""
        raise MissingDependencyError(f"Optional dependency '{module}' is not installed.{hint}") from exc


def has_module(module: str) -> bool:
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logger


def write_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
