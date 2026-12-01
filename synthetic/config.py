"""Experiment configuration files.

Each YAML file in ``configs/synthetic`` describes one benchmark column: the
data, the network, the training budget and the evaluation grid. See
``configs/synthetic/README.md`` for the fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

MODELS = ("vpsde", "otcfm")


def _require(mapping: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise ValueError(f"{where} is missing {missing}")


def validate(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` if a required field is missing."""
    _require(cfg, ("name", "model", "data", "network", "training", "evaluation"), "config")
    if cfg["model"] not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {cfg['model']!r}")
    _require(cfg["data"], ("distribution", "size", "seed", "standardize"), "data")
    _require(cfg["network"], ("type",), "network")
    _require(cfg["training"], ("epochs", "batch_size", "lr"), "training")
    _require(cfg["evaluation"], ("num_points", "times"), "evaluation")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and check a YAML configuration."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    return cfg


def time_grid(cfg: dict[str, Any]) -> list[float]:
    """Return the evaluation times.

    ``evaluation.times`` is either ``{values: [...]}`` or
    ``{start, stop, num}`` for ``numpy.linspace``. With ``mirror: true`` the
    grid is replaced by ``sorted(1 - t)``, which maps the diffusion grid near
    the data endpoint ``t = 0`` to the flow-matching grid near ``t = 1``.
    """
    times = cfg["evaluation"]["times"]
    if "values" in times:
        grid = [float(t) for t in times["values"]]
    else:
        grid = [float(t) for t in np.linspace(times["start"], times["stop"], int(times["num"]))]
    if times.get("mirror", False):
        grid = sorted(1.0 - t for t in grid)
    return grid
