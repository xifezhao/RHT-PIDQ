"""Atomic JSON checkpoint manager for long-running Colab GPU experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class CheckpointManager:
    """Persists completed sub-task results atomically so interrupted runs resume cleanly."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._state: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {"completed": {}}

    def has(self, key: str) -> bool:
        """Return True if a sub-task key has already been completed and persisted."""
        return key in self._state["completed"]

    def get(self, key: str) -> Any:
        """Retrieve the persisted result for a completed sub-task key."""
        return self._state["completed"][key]

    def set(self, key: str, value: Any) -> None:
        """Record a sub-task result and flush atomically to disk."""
        self._state["completed"][key] = value
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(self._state, f, indent=2)
        tmp_path.replace(self.path)

    def all_completed(self) -> dict[str, Any]:
        """Return all completed sub-task results."""
        return dict(self._state["completed"])
