from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

SCIENTIFIC_PROTOCOL_VERSION = "2026-07-14-v3"


def _resolve_paths(obj: Any, root: Path) -> Any:
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if key.endswith("_dir") or key.endswith("_path") or key in {"project_root"}:
                if isinstance(value, str) and value:
                    p = Path(value).expanduser()
                    out[key] = str((root / p).resolve()) if not p.is_absolute() else str(p.resolve())
                else:
                    out[key] = value
            else:
                out[key] = _resolve_paths(value, root)
        return out
    if isinstance(obj, list):
        return [_resolve_paths(v, root) for v in obj]
    return obj


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and resolve relative paths from project root."""
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    project_root = Path(cfg.get("project_root", path.parent.parent)).expanduser()
    if not project_root.is_absolute():
        project_root = (path.parent / project_root).resolve()
    cfg["project_root"] = str(project_root)
    cfg = _resolve_paths(cfg, project_root)
    cfg["config_path"] = str(path)
    cfg["config_hash"] = config_hash(cfg)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Hash scientific choices while excluding machine- and run-control fields."""
    payload = copy.deepcopy({k: v for k, v in cfg.items() if k not in {"config_hash", "config_path"}})
    payload.pop("project_root", None)
    payload.pop("execution", None)
    payload.pop("paths", None)
    validation = payload.get("validation")
    if isinstance(validation, dict):
        for key in (
            "run_development_folds", "run_locked_holdout", "holdout_unlock_phrase",
            "max_outer_folds",
        ):
            validation.pop(key, None)
    payload["_scientific_protocol_version"] = SCIENTIFIC_PROTOCOL_VERSION
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
