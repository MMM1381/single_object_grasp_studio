"""Run folders and path-traversal-safe artifact access."""

import json
import re
import time
import uuid
from pathlib import Path

RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")


def new_run_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def new_cache_dir(runs_root, tag):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(tag))[:40]
    folder = Path(runs_root) / "_cache" / f"{safe}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _inside(path, folder):
    try:
        path.relative_to(folder)
        return True
    except ValueError:
        return False


def safe_artifact_path(runs_root, run_id, rel_path):
    if not run_id or not RUN_ID_RE.fullmatch(run_id):
        return None
    runs_root = Path(runs_root).resolve()
    folder = (runs_root / run_id).resolve()
    if not _inside(folder, runs_root):
        return None
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    path = (folder / rel).resolve()
    if _inside(path, folder) and path.is_file():
        return path
    return None


def read_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
