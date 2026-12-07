"""Configuration loading. Values come from configs/default.yaml, overridable by a user YAML."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_update(base: dict, other: dict) -> dict:
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, key: str) -> Path:
        """Resolve a data path from the ``paths`` section relative to the project root."""
        p = Path(self.get(f"paths.{key}"))
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> Config:
    """Defaults from configs/default.yaml, overridden by ``path`` or else by the file named in the
    ``NFK_CONFIG`` environment variable (used by the dashboard and the Colab notebook)."""
    path = path or os.environ.get("NFK_CONFIG") or None
    if path is not None and not Path(path).exists() and (PROJECT_ROOT / path).exists():
        path = PROJECT_ROOT / path
    raw: dict[str, Any] = {}
    if DEFAULT_CONFIG.exists():
        raw = yaml.safe_load(DEFAULT_CONFIG.read_text()) or {}
    if path is not None:
        user = yaml.safe_load(Path(path).read_text()) or {}
        raw = _deep_update(copy.deepcopy(raw), user)
    return Config(raw)
