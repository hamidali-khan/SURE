"""Helpers for persisting results to Google Drive.

Google Colab mounts Drive at ``/content/drive``. These helpers abstract
over pathing, JSON/YAML/torch serialisation, and directory layout under
``MyDrive/SURE_Results``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml


DEFAULT_RESULTS_ROOT = Path("/content/drive/MyDrive/SURE_Results")


def get_results_root(root: Optional[Path] = None) -> Path:
    """Return the results root, creating it if necessary."""
    path = Path(root) if root is not None else DEFAULT_RESULTS_ROOT
    path.mkdir(parents=True, exist_ok=True)
    return path


def experiment_dir(
    phase: str,
    dataset: str,
    target: str | int,
    method: str,
    seed: int,
    root: Optional[Path] = None,
) -> Path:
    """Return the canonical experiment directory for a run."""
    root = get_results_root(root)
    path = root / phase / dataset / f"target_{target}" / method / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Serialise ``data`` as JSON (handles dataclasses and tensors)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o: Any) -> Any:
        if is_dataclass(o):
            return asdict(o)
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Not JSON serialisable: {type(o)}")

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_default)


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_yaml(data: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_yaml(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_torch(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def load_torch(path: Path, map_location: str = "cpu") -> Any:
    return torch.load(Path(path), map_location=map_location)
