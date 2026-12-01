"""Jacobian-vector products and dense Jacobians of a vector field.

All functions act row by row: ``x`` has shape ``(N, D)`` and row ``i`` uses
the Jacobian ``J(x_i) = d field(x_i, t) / d x_i``.

Freeze the network parameters (``model.requires_grad_(False)``) before
calling these functions. Gradient mode is left on because the reverse-mode
products need it, and with frozen parameters no graph is kept for them.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, Literal

import torch

from .fields import Time, VectorField, time_tensor

JacobianMode = Literal["jacfwd", "jvp"]


@contextlib.contextmanager
def math_attention() -> Iterator[None]:
    """Restrict ``scaled_dot_product_attention`` to its math backend.

    Forward-mode AD is not implemented for the fused attention kernels. The
    reverse-mode products use the same backend, so that ``J v`` and
    ``J^T u`` differentiate the same function and ``J^T J`` stays symmetric
    positive semidefinite.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        yield


def jvp(field: VectorField, x: torch.Tensor, t: Time, v: torch.Tensor) -> torch.Tensor:
    """Return ``J(x_i) v_i`` for every row, by forward-mode AD."""
    x = x.detach()
    with math_attention():
        _, out = torch.func.jvp(lambda z: field(z, t), (x,), (v,))
    return out


def vjp(field: VectorField, x: torch.Tensor, t: Time, u: torch.Tensor) -> torch.Tensor:
    """Return ``J(x_i)^T u_i`` for every row, by reverse-mode AD.

    Rows do not interact in ``field``, so the gradient of
    ``sum_i <u_i, field(x)_i>`` with respect to ``x`` stacks the products.
    """
    x = x.detach().requires_grad_(True)
    u = u.detach()
    with torch.enable_grad(), math_attention():
        out = field(x, t)
        if not out.requires_grad:
            # The field does not depend on x, so J = 0.
            return torch.zeros_like(x).detach()
        (grad,) = torch.autograd.grad((out * u).sum(), x, allow_unused=True)
    return torch.zeros_like(x).detach() if grad is None else grad


def jtj_matvec(field: VectorField, x: torch.Tensor, t: Time, v: torch.Tensor) -> torch.Tensor:
    """Return ``J^T (J v)`` for every row: one forward-mode and one reverse-mode pass."""
    return vjp(field, x, t, jvp(field, x, t, v))


def full_jacobian(
    field: VectorField,
    x: torch.Tensor,
    t: Time,
    mode: JacobianMode = "jacfwd",
) -> torch.Tensor:
    """Return the dense Jacobians, shape ``(N, D, D)``.

    Args:
        field: Vector field.
        x: Points, shape ``(N, D)``.
        t: Time at which the field is evaluated.
        mode: ``"jacfwd"`` uses ``vmap(jacfwd)`` and evaluates all ``D``
            tangent directions in one call. ``"jvp"`` builds the columns
            with ``D`` separate forward-mode products and needs less memory.
    """
    if x.ndim != 2:
        raise ValueError(f"x must have shape (N, D), got {tuple(x.shape)}")
    if mode == "jacfwd":
        t_tensor = time_tensor(t, x)

        def single(xi: torch.Tensor) -> torch.Tensor:
            return field(xi.unsqueeze(0), t_tensor).squeeze(0)

        with math_attention():
            return torch.func.vmap(torch.func.jacfwd(single))(x.detach())
    if mode == "jvp":
        n, d = x.shape
        jac = torch.zeros(n, d, d, device=x.device, dtype=x.dtype)
        eye = torch.eye(d, device=x.device, dtype=x.dtype)
        for j in range(d):
            jac[:, :, j] = jvp(field, x, t, eye[j].unsqueeze(0).expand(n, -1))
        return jac
    raise ValueError(f"mode must be 'jacfwd' or 'jvp', got {mode!r}")
