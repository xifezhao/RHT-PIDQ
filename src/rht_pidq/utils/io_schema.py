"""Structured YAML, JSON, and CSV I/O helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a JSON file atomically."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(out)
    return out


def save_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write a list of flat dictionaries to a CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    fieldnames = list(rows[0].keys())
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out
