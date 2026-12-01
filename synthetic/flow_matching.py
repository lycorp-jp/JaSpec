"""OT-CFM model of the synthetic benchmarks.

The conditional path is

    x_t = (1 - t) x_0 + t x_1,    u_t = x_1 - x_0,

with Gaussian noise ``x_0 ~ N(0, I)`` drawn for each data point ``x_1``, so
noise is at ``t = 0`` and data at ``t = 1``. The network is trained with
``E || v(x_t, t) - u_t ||^2`` and ``t ~ U(0, 1)``.
"""

from __future__ import annotations

import torch
from torch import nn

from . import DGM_GEOMETRY  # noqa: F401
from models.training import LightningDGM


class OTFlowMatchingModel(nn.Module):
    """Velocity network with the conditional path of this module."""

    def __init__(self, velocity_net: nn.Module):
        super().__init__()
        self.velocity_net = velocity_net

    def velocity(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.velocity_net(x, t)

    def sample_conditional_path(self, x_1: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_0 = torch.randn_like(x_1)
        t = t.reshape(x_1.shape[:1] + (1,) * (x_1.ndim - 1))
        return (1 - t) * x_0 + t * x_1, x_1 - x_0

    @torch.no_grad()
    def sample(self, num: int, dim: int, *, steps: int = 100, batch_size: int = 128) -> torch.Tensor:
        """Draw samples with ``steps`` Euler steps from ``t = 0`` to ``t = 1``."""
        device = next(self.parameters()).device
        samples = []
        for start in range(0, num, batch_size):
            x = torch.randn(min(batch_size, num - start), dim, device=device)
            for t in torch.linspace(0.0, 1.0, steps + 1, device=device)[:-1]:
                x = x + self.velocity(x, t.expand(x.shape[0])) / steps
            samples.append(x.cpu())
        return torch.cat(samples)


class LightningFlowMatching(LightningDGM):
    """Training module with the conditional flow-matching loss."""

    def __init__(self, flow_matching_model: OTFlowMatchingModel, optim_partial=None):
        kwargs = {} if optim_partial is None else {"optim_partial": optim_partial}
        super().__init__(**kwargs)
        self.flow_matching_model = flow_matching_model

    @property
    def dgm(self) -> nn.Module:
        return self.flow_matching_model

    def loss(self, batch: torch.Tensor) -> torch.Tensor:
        t = torch.rand((batch.shape[0],), device=batch.device)
        x_t, u_t = self.flow_matching_model.sample_conditional_path(batch, t)
        v = self.flow_matching_model.velocity(x_t, t)
        return (v - u_t).square().flatten(start_dim=1).sum(dim=1).mean()
