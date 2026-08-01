from __future__ import annotations

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQUIRED = [
    "numpy", "pandas", "scipy", "scikit-learn", "requests", "PyYAML",
    "matplotlib", "lightgbm", "torch", "tqdm", "psutil", "pytest",
    "jupyterlab", "ipykernel", "nbformat",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    failures = []
    packages = {}
    for package in REQUIRED:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "MISSING"
            failures.append(package)
    try:
        import torch
        accelerator = "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        accelerator = "unavailable"
    writable = {}
    for rel in ["data", "results"]:
        path = root / rel
        path.mkdir(exist_ok=True)
        probe = path / ".write_test"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            writable[rel] = True
        except OSError:
            writable[rel] = False
            failures.append(f"writable:{rel}")
    report = {
        "project_root": str(root),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_accelerator": accelerator,
        "packages": packages,
        "writable": writable,
    }
    print(json.dumps(report, indent=2))
    if sys.version_info[:2] != (3, 11):
        print("WARNING: Python 3.11 is the reference environment; current interpreter differs.")
    if failures:
        raise SystemExit(f"Environment check failed: {failures}")
    print("Environment check passed.")


if __name__ == "__main__":
    main()
