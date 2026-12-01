"""Vector fields of generative ODEs.

JaSpec-LID reads the local intrinsic dimension from the Jacobian of the
deterministic vector field that carries noise to data. In this package a
vector field is any callable ``field(x, t)`` that maps a batch ``x`` of shape
``(N, D)`` and a time ``t`` (a Python float or a 0-dim tensor) to a tensor of
shape ``(N, D)``. Rows must not interact, so put networks in ``eval()`` mode
before use.
"""

from __future__ import annotations

from typing import Callable, Union

import torch

Time = Union[float, torch.Tensor]
VectorField = Callable[[torch.Tensor, Time], torch.Tensor]


def time_tensor(t: Time, x: torch.Tensor) -> torch.Tensor:
    """Return ``t`` as a tensor on the device and dtype of ``x``."""
    if isinstance(t, torch.Tensor):
        return t.to(device=x.device, dtype=x.dtype)
    return torch.tensor(t, device=x.device, dtype=x.dtype)


def probability_flow_field(sde, **score_kwargs) -> VectorField:
    """Probability flow ODE of a diffusion model.

    For a forward SDE ``dx = f(x, t) dt + g(t) dW``, the ODE
    ``dx/dt = f(x, t) - g(t)^2 / 2 * score(x, t)`` has the same marginals
    (Song et al., 2021). ``sde`` must provide ``drift(x, t)``, ``diff(t)``
    and ``score(x, t)``, where ``drift`` and ``score`` take a per-sample time
    vector of shape ``(N,)``. The VP-SDE class used in the experiments
    (``models.diffusions.sdes.VpSde`` in ``third_party/dgm_geometry``) has
    this interface.

    Args:
        sde: The diffusion model.
        **score_kwargs: Extra keyword arguments passed to ``sde.score``.
    """

    def field(x: torch.Tensor, t: Time) -> torch.Tensor:
        t = time_tensor(t, x)
        if t.numel() != 1:
            raise ValueError(f"probability_flow_field takes a single time, got shape {tuple(t.shape)}")
        t = t.reshape(())
        t_batch = t.expand(x.shape[0])
        return sde.drift(x, t_batch) - 0.5 * sde.diff(t) ** 2 * sde.score(x, t_batch, **score_kwargs)

    return field


def velocity_field(model) -> VectorField:
    """Velocity field ``dx/dt = v(x, t)`` of a flow-matching model.

    Calls ``model.velocity(x, t)`` when the model has that method and
    ``model(x, t)`` otherwise, with ``t`` expanded to shape ``(N,)``. A time
    vector of shape ``(N,)`` is passed through unchanged.
    """
    call = model.velocity if hasattr(model, "velocity") else model

    def field(x: torch.Tensor, t: Time) -> torch.Tensor:
        t = time_tensor(t, x)
        if t.numel() == 1:
            t = t.reshape(()).expand(x.shape[0])
        elif t.shape != (x.shape[0],):
            raise ValueError(f"t must be a single time or have shape (N,), got {tuple(t.shape)}")
        return call(x, t)

    return field
