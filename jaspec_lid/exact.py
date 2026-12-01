"""Exact path: singular values of the dense Jacobian and the hard count.

JaSpec-LID at threshold ``tau`` is the number of singular values of
``J_t(x)`` below ``tau``. For moderate ``D`` the Jacobian is formed densely
and decomposed with an SVD; the exact entries of the synthetic benchmark
tables use this path.
"""

from __future__ import annotations

from typing import Sequence

import torch

from .fields import Time, VectorField
from .jacobian import JacobianMode, full_jacobian


def singular_values(
    field: VectorField,
    x: torch.Tensor,
    t: Time,
    *,
    batch_size: int | None = None,
    mode: JacobianMode = "jacfwd",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return the singular values of ``J_t(x_i)`` for every row of ``x``.

    Args:
        field: Vector field, see :mod:`jaspec_lid.fields`.
        x: Points, shape ``(N, D)``.
        t: Evaluation time.
        batch_size: Number of Jacobians formed at once. ``None`` forms all
            ``N`` at once. With ``mode="jacfwd"`` one call evaluates the
            field on ``batch_size * D`` tangent directions, so large ``D``
            needs a small batch.
        mode: ``"jacfwd"`` or ``"jvp"``, see :func:`full_jacobian`.
        device: Device for the computation. Defaults to the device of ``x``.

    Returns:
        Tensor of shape ``(N, D)`` on the CPU, in descending order.
    """
    if x.ndim != 2:
        raise ValueError(f"x must have shape (N, D), got {tuple(x.shape)}")
    device = torch.device(device) if device is not None else x.device
    batch_size = x.shape[0] if batch_size is None else int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    values = []
    for start in range(0, x.shape[0], batch_size):
        jac = full_jacobian(field, x[start : start + batch_size].to(device), t, mode=mode)
        values.append(torch.linalg.svdvals(jac).detach().cpu())
        del jac
    return torch.cat(values, dim=0)


def hard_count(
    singular_values: torch.Tensor,
    thresholds: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Return JaSpec-LID, the number of singular values below each threshold.

    Args:
        singular_values: Shape ``(N, D)``.
        thresholds: Shape ``(T,)``.

    Returns:
        Tensor of shape ``(N, T)`` (float64).
    """
    values = singular_values.detach().cpu().double()
    taus = torch.as_tensor(thresholds, dtype=torch.float64).reshape(-1)
    return (values[:, :, None] < taus[None, None, :]).sum(dim=1).double()
