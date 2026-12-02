"""Small helpers for detecting complete local Hugging Face model snapshots."""
from __future__ import annotations

import os
from pathlib import Path


def cached_model_snapshot(
    repo_id_or_path: str | Path,
    required_files: tuple[str, ...],
) -> Path | None:
    """Return a local model path only when its config and required assets exist."""
    model_path = Path(repo_id_or_path).expanduser()
    if model_path.is_dir():
        return model_path if all((model_path / name).is_file() for name in required_files) else None

    repo_id = str(repo_id_or_path).strip().strip("/")
    if not repo_id or not required_files:
        return None

    explicit_cache = os.environ.get("HF_HUB_CACHE")
    if explicit_cache:
        cache_root = Path(explicit_cache).expanduser()
    elif os.environ.get("HF_HOME"):
        cache_root = Path(os.environ["HF_HOME"]).expanduser() / "hub"
    elif os.environ.get("XDG_CACHE_HOME"):
        cache_root = Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "huggingface" / "hub"
    else:
        cache_root = Path.home() / ".cache" / "huggingface" / "hub"

    snapshots = cache_root / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    try:
        candidates = sorted(
            (path for path in snapshots.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None

    for candidate in candidates:
        if all((candidate / name).is_file() for name in required_files):
            return candidate
    return None
