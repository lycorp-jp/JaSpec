"""Synthetic datasets with known local intrinsic dimension."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from . import DGM_GEOMETRY  # noqa: F401
from data.datasets.generated import LIDSyntheticDataset
from data.distributions import AffineManifoldMixture, SquigglyManifoldMixture

from .idr import IDREmbedding, fit_fmnist_pca


def build_distribution(data_cfg: dict[str, Any], data_root: str | Path = "datasets"):
    """Build the distribution described by the ``data`` section of a config.

    ``distribution`` is ``affine`` (``AffineManifoldMixture``), ``squiggly``
    (``SquigglyManifoldMixture``) or ``idr`` (an ``IDREmbedding`` of the
    distribution in ``base``). ``kwargs`` are passed to the constructor. For
    ``idr``, ``idr.basis_file`` may name a ``torch.save`` file with entries
    ``mu`` and ``U``, which is then used instead of fitting the PCA basis.
    """
    kind = data_cfg["distribution"]
    if kind == "affine":
        return AffineManifoldMixture(**data_cfg["kwargs"])
    if kind == "squiggly":
        return SquigglyManifoldMixture(**data_cfg["kwargs"])
    if kind == "idr":
        idr = data_cfg["idr"]
        if idr.get("basis_file"):
            # A basis saved with torch.save, used instead of fitting the PCA basis.
            basis = torch.load(idr["basis_file"], map_location="cpu", weights_only=True)
            mu, U = basis["mu"].float(), basis["U"].float()
        else:
            mu, U = fit_fmnist_pca(
                data_root,
                n_samples=idr["pca_samples"],
                target_class=idr["target_class"],
                k=idr["k"],
                seed=idr["pca_seed"],
            )
        return IDREmbedding(
            build_distribution(data_cfg["base"], data_root),
            mu,
            U,
            rff_dim=idr["rff_dim"],
            sigma=idr["sigma"],
            bias_terms=idr["bias_terms"],
            out_shape=tuple(idr["out_shape"]),
            clamp01=idr["clamp01"],
            seed=idr["rff_seed"],
        )
    raise ValueError(f"unknown distribution {kind!r}")


def build_dataset(cfg: dict[str, Any], data_root: str | Path = "datasets") -> tuple[torch.Tensor, torch.Tensor]:
    """Return the training points, flattened to ``(N, D)``, and their true LID.

    The points are drawn with ``data.seed``. With ``data.standardize`` every
    coordinate is shifted and scaled by the mean and standard deviation of
    the whole training set.
    """
    data_cfg = cfg["data"]
    dataset = LIDSyntheticDataset(
        size=int(data_cfg["size"]),
        distribution=build_distribution(data_cfg, data_root),
        standardize=bool(data_cfg["standardize"]),
        seed=int(data_cfg["seed"]),
    )
    x = dataset.x.reshape(dataset.x.shape[0], -1).float()
    return x, dataset.lid.long()


def evaluation_points(
    x: torch.Tensor, lid: torch.Tensor, num_points: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first ``num_points`` training points and their true LID."""
    if num_points > x.shape[0]:
        raise ValueError(f"num_points={num_points} exceeds the dataset size {x.shape[0]}")
    return x[:num_points].clone(), lid[:num_points].clone()
