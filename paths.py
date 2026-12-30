"""Portable dataset path resolution for FIVES and CHASE_DB1."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _first_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def resolve_fives_dir() -> Path:
    """Resolve local FIVES dataset directory via FIVES_DATA_DIR or ./datasets/FIVES."""
    env = os.environ.get("FIVES_DATA_DIR", "").strip()
    if env:
        return Path(env)
    return _first_existing([
        ROOT / "datasets" / "FIVES",
        ROOT.parent / "datasets" / "FIVES",
    ])


def resolve_chasedb1_dir() -> Path:
    """Resolve local CHASE_DB1 dataset directory via CHASE_DATA_DIR or ./datasets/CHASEDB1."""
    env = os.environ.get("CHASE_DATA_DIR", "").strip()
    if env:
        return Path(env)
    return _first_existing([
        ROOT / "datasets" / "CHASEDB1",
        ROOT.parent / "datasets" / "CHASEDB1",
    ])
