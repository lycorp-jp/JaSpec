"""Score and velocity networks of the synthetic benchmarks."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from . import DGM_GEOMETRY  # noqa: F401
from models.diffusions.networks import MLPUnet, UNet2D


class UNet2DFlatAdapter(nn.Module):
    """Apply a UNet2D to flat vectors.

    Inputs of shape ``(N, C * H * W)`` are reshaped to images, passed through
    the UNet, and flattened again, so the network defines a vector field on
    ``R^D``.
    """

    def __init__(self, unet2d: nn.Module, C: int, H: int, W: int):
        super().__init__()
        self.unet2d = unet2d
        self.C, self.H, self.W = C, H, W
        self.D = C * H * W

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.shape[0], self.C, self.H, self.W)
        elif x.ndim != 4:
            raise ValueError(f"expected x of shape (N, D) or (N, C, H, W), got {tuple(x.shape)}")
        out = self.unet2d(x, t)
        return out.view(out.shape[0], self.D)


def build_network(cfg: dict[str, Any]) -> nn.Module:
    """Build the network described by the ``network`` section of a config.

    ``type: mlp_unet`` takes ``data_dim``, ``hidden_sizes`` and
    ``time_embedding_dim``. ``type: unet2d`` takes ``image_shape`` (C, H, W)
    and the UNet2D keyword arguments in ``kwargs``; the UNet is wrapped in
    :class:`UNet2DFlatAdapter`.
    """
    net = cfg["network"]
    if net["type"] == "mlp_unet":
        return MLPUnet(
            int(net["data_dim"]),
            hidden_sizes=tuple(net["hidden_sizes"]),
            time_embedding_dim=int(net["time_embedding_dim"]),
        )
    if net["type"] == "unet2d":
        kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in net["kwargs"].items()}
        C, H, W = (int(s) for s in net["image_shape"])
        return UNet2DFlatAdapter(UNet2D(**kwargs), C=C, H=H, W=W)
    raise ValueError(f"unknown network type {net['type']!r}")
