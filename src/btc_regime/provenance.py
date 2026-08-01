from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

from .utils import file_sha256


TRACKED_PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "requests",
    "PyYAML", "matplotlib", "lightgbm", "torch", "tqdm", "psutil",
]


def _git_commit(project_root: str | Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except Exception:
        return None


def runtime_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    packages: dict[str, str] = {}
    for package in TRACKED_PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not-installed"
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": cfg.get("config_hash"),
        "config_path": cfg.get("config_path"),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": _git_commit(cfg.get("project_root", ".")),
        "packages": packages,
    }


def write_run_provenance(cfg: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    config_path = output / "resolved_config.yaml"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(runtime_manifest(cfg), handle, indent=2, default=str)
    clean_cfg = {k: v for k, v in cfg.items() if k != "config_path"}
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(clean_cfg, handle, sort_keys=False)
    return manifest_path, config_path

def write_completion_manifest(
    cfg: dict[str, Any], output_dir: str | Path, table_counts: dict[str, int]
) -> Path:
    """Write an atomic completion record with hashes of the aggregate research outputs."""
    output = Path(output_dir)
    files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "run_complete.json":
            files[path.name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    payload = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": cfg.get("config_hash"),
        "table_counts": {key: int(value) for key, value in table_counts.items()},
        "files": files,
    }
    path = output / "run_complete.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    temp.replace(path)
    return path

