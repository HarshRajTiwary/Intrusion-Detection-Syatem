"""Shared filesystem boundaries and atomic metadata writes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


def event_path(root: Path, path: Path, event_id: str) -> Path:
    """Allow exactly root/date/event_id, rejecting links and redirected ancestors."""
    root = root.resolve()
    path = Path(path).absolute()
    relative = path.relative_to(root)
    if len(relative.parts) != 2 or relative.name != event_id:
        raise ValueError(f"Invalid event directory: {path}")
    for item in (path.parent, path):
        if item.is_symlink() or (hasattr(item, "is_junction") and item.is_junction()):
            raise ValueError(f"Linked event directory is not allowed: {item}")
    resolved = path.resolve()
    if resolved != path or root not in resolved.parents:
        raise ValueError(f"Event directory escapes storage root: {path}")
    return resolved


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
