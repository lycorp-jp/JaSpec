"""Scalable path: stochastic Lanczos quadrature on ``M = J^T J``.

For large ``D`` the Jacobian is never formed. For each point we draw ``K``
Rademacher probes ``v`` and run ``m`` Lanczos steps on ``M = J_t^T J_t``
started from ``v``; each product ``M w`` costs one forward-mode and one
reverse-mode pass through the field. The tridiagonal ``T_m`` gives the
quadrature

    v^T g(sqrt(M)) v  ~=  ||v||^2 sum_j w_j^2 g(sqrt(lambda_j)),

where ``lambda_j`` are the eigenvalues of ``T_m`` and ``w_j`` the first
components of its eigenvectors. Averaging over probes estimates
``Tr g(sqrt(J^T J)) = sum_i g(sigma_i(J))``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from .fields import Time, VectorField
from .jacobian import jtj_matvec


@dataclass
class LanczosArtifact:
    """Lanczos tridiagonals of ``J^T J``.

    Attributes:
        alphas: Diagonals, shape ``(N, K, m)``.
        betas: Off-diagonals, shape ``(N, K, m - 1)``.
        probe_norm_sqs: Squared probe norms, shape ``(N, K)``.
    """

    alphas: torch.Tensor
    betas: torch.Tensor
    probe_norm_sqs: torch.Tensor


def rademacher_probes(
    n: int, k: int, d: int, *, seed: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return ``(n, k, d)`` Rademacher probes drawn from a fixed seed.

    The global random state is restored afterwards.
    """
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return torch.randint(0, 2, (n, k, d), device=device, dtype=dtype) * 2 - 1


def _lanczos_batched(
    matvec: Callable[[torch.Tensor], torch.Tensor], v0: torch.Tensor, num_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lanczos for all points and probes at once. ``v0`` has shape ``(n, k, d)``."""
    n, k, _ = v0.shape
    device, dtype = v0.device, v0.dtype
    w = v0 / torch.norm(v0, dim=2, keepdim=True)
    alpha = torch.zeros(n, k, num_steps, device=device, dtype=dtype)
    beta = torch.zeros(n, k, num_steps - 1, device=device, dtype=dtype)
    w_prev = torch.zeros_like(w)
    beta_prev = torch.zeros(n, k, 1, device=device, dtype=dtype)
    active = torch.ones(n, k, 1, device=device, dtype=dtype)
    for j in range(num_steps):
        u = matvec(w)
        alpha[:, :, j] = torch.sum(w * u, dim=2) * active.squeeze(2)
        u = u - alpha[:, :, j : j + 1] * w - beta_prev * w_prev
        if j < num_steps - 1:
            beta_j = torch.norm(u, dim=2, keepdim=True)
            # A probe whose Krylov space is exhausted stops with zero entries.
            active = active * (1 - (beta_j < 1e-12).to(dtype))
            beta[:, :, j] = (beta_j * active).squeeze(2)
            w_prev = w
            safe_beta = torch.where(beta_j > 1e-12, beta_j, torch.ones_like(beta_j))
            w = (u / safe_beta) * active
            beta_prev = beta[:, :, j : j + 1]
    return alpha, beta


def _lanczos_probe_loop(
    matvec: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    probes: torch.Tensor,
    num_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lanczos one probe at a time, so each product sees only ``n`` rows."""
    n, k, _ = probes.shape
    device, dtype = x.device, x.dtype
    alphas = torch.zeros(n, k, num_steps, device=device, dtype=dtype)
    betas = torch.zeros(n, k, num_steps - 1, device=device, dtype=dtype)
    for p in range(k):
        q = probes[:, p, :]
        w = q / (q.norm(dim=1, keepdim=True) + 1e-12)
        w_prev = torch.zeros_like(w)
        beta_prev = torch.zeros(n, 1, device=device, dtype=dtype)
        for j in range(num_steps):
            u = matvec(x, w)
            alpha_j = (w * u).sum(dim=1).detach()
            alphas[:, p, j] = alpha_j
            u_new = u - alpha_j.unsqueeze(1) * w - beta_prev * w_prev
            del u
            beta_j = u_new.norm(dim=1).detach()
            if j < num_steps - 1:
                betas[:, p, j] = beta_j
                w_prev = w
                beta_prev = beta_j.unsqueeze(1)
                w = (u_new / (beta_j.unsqueeze(1) + 1e-12)).detach()
            del u_new
    return alphas, betas


def lanczos_jtj(
    field: VectorField,
    x: torch.Tensor,
    t: Time,
    *,
    num_probes: int = 6,
    num_steps: int = 5,
    seed: int = 42,
    batch_probes: bool = True,
    chunk_size: int | None = None,
    device: torch.device | str | None = None,
) -> LanczosArtifact:
    """Run ``num_steps`` Lanczos steps on ``J_t^T J_t`` from Rademacher probes.

    Args:
        field: Vector field.
        x: Points, shape ``(N, D)``.
        t: Evaluation time.
        num_probes: Probes ``K`` per point. The paper uses ``K = 6``.
        num_steps: Lanczos steps ``m``. The paper uses ``m = 5``.
        seed: Seed of the probes. All ``N`` probe sets are drawn at once,
            so the same ``seed`` gives the same probes for every time.
        batch_probes: If true, all probes of a chunk go through the field in
            one call (``chunk * K`` rows). If false, probes are processed one
            at a time, which needs less memory for large image models.
        chunk_size: Number of points processed together. ``None`` uses all.
        device: Device for the computation. Defaults to the device of ``x``.

    Returns:
        :class:`LanczosArtifact` on the CPU.
    """
    if x.ndim != 2:
        raise ValueError(f"x must have shape (N, D), got {tuple(x.shape)}")
    if num_probes < 1 or num_steps < 1:
        raise ValueError("num_probes and num_steps must be positive")
    device = torch.device(device) if device is not None else x.device
    n, d = x.shape
    chunk_size = n if chunk_size is None else int(chunk_size)
    probes = rademacher_probes(n, num_probes, d, seed=seed, device=device, dtype=x.dtype)
    norm_sqs = torch.sum(probes * probes, dim=-1)

    alphas, betas = [], []
    for start in range(0, n, chunk_size):
        xb = x[start : start + chunk_size].to(device)
        vb = probes[start : start + chunk_size]
        b = xb.shape[0]
        if batch_probes:
            x_rep = xb[:, None, :].expand(b, num_probes, d).contiguous().view(b * num_probes, d)

            def matvec(w: torch.Tensor) -> torch.Tensor:
                out = jtj_matvec(field, x_rep, t, w.reshape(b * num_probes, d))
                return out.view(b, num_probes, d)

            a, bt = _lanczos_batched(matvec, vb, num_steps)
        else:
            a, bt = _lanczos_probe_loop(
                lambda xx, w: jtj_matvec(field, xx, t, w), xb, vb, num_steps
            )
        alphas.append(a.detach().cpu())
        betas.append(bt.detach().cpu())
    return LanczosArtifact(
        alphas=torch.cat(alphas, dim=0),
        betas=torch.cat(betas, dim=0),
        probe_norm_sqs=norm_sqs.detach().cpu(),
    )


def _tridiagonal_eigh(artifact: LanczosArtifact) -> tuple[torch.Tensor, torch.Tensor]:
    alphas = artifact.alphas.detach().cpu().double()
    betas = artifact.betas.detach().cpu().double()
    norm_sqs = artifact.probe_norm_sqs.detach().cpu().double()
    if alphas.ndim != 3 or norm_sqs.shape != alphas.shape[:2] or betas.shape != alphas.shape[:2] + (alphas.shape[2] - 1,):
        raise ValueError("unexpected Lanczos artifact shapes")
    if not (torch.isfinite(alphas).all() and torch.isfinite(betas).all() and torch.isfinite(norm_sqs).all()):
        raise ValueError("the Lanczos artifact contains values that are not finite")
    tridiagonal = torch.diag_embed(alphas)
    if alphas.shape[-1] > 1:
        tridiagonal = tridiagonal + torch.diag_embed(betas, offset=1) + torch.diag_embed(betas, offset=-1)
    return torch.linalg.eigh(tridiagonal)


def _audit_eigenvalues(eigenvalues: torch.Tensor, relative_tolerance: float) -> dict[str, float | int]:
    if relative_tolerance <= 0:
        raise ValueError("relative_tolerance must be positive")
    scale = eigenvalues.clamp_min(0).amax(dim=-1, keepdim=True).clamp_min(1e-30)
    relative = ((-eigenvalues).clamp_min(0) / scale).amax(dim=-1)
    return {
        "ritz_values": int(eigenvalues.numel()),
        "negative_ritz_values": int((eigenvalues < 0).sum()),
        "material_negative_ritz_values": int((eigenvalues < -relative_tolerance * scale).sum()),
        "max_relative_negative_magnitude": float(relative.max()),
        "relative_tolerance": float(relative_tolerance),
    }


def lanczos_psd_audit(artifact: LanczosArtifact, *, relative_tolerance: float = 1e-4) -> dict[str, float | int]:
    """Count negative Ritz values of the tridiagonals of ``J^T J``.

    ``J^T J`` is positive semidefinite, so negative Ritz values can only come
    from rounding. A negative value whose magnitude exceeds
    ``relative_tolerance`` times the largest Ritz value of the same
    tridiagonal is counted as material; it points to a broken operator, for
    example ``J v`` and ``J^T u`` computed from different functions.
    """
    eigenvalues, _ = _tridiagonal_eigh(artifact)
    return _audit_eigenvalues(eigenvalues, relative_tolerance)


def ritz_nodes_and_weights(
    artifact: LanczosArtifact, *, relative_tolerance: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return quadrature nodes and weights for ``Tr g(sqrt(J^T J))``.

    Nodes are ``sqrt(max(lambda_j, 0))`` for the Ritz values ``lambda_j`` of
    each tridiagonal, so they approximate singular values of ``J``. Negative
    Ritz values are set to zero; a warning is issued when any of them is
    material in the sense of :func:`lanczos_psd_audit`. Weights include
    ``||v||^2`` and the average over probes, so
    ``(weights * g(nodes)).sum(dim=(1, 2))`` is the per-point estimate.

    Returns:
        ``(nodes, weights)``, each of shape ``(N, K, m)``, float64.
    """
    eigenvalues, eigenvectors = _tridiagonal_eigh(artifact)
    audit = _audit_eigenvalues(eigenvalues, relative_tolerance)
    if audit["material_negative_ritz_values"] > 0:
        warnings.warn(
            f"{audit['material_negative_ritz_values']} Ritz values of J^T J are negative beyond the "
            f"relative tolerance {relative_tolerance:g} (largest relative magnitude "
            f"{audit['max_relative_negative_magnitude']:.3g}); check that the field is "
            "deterministic and that J v and J^T u use the same computation",
            RuntimeWarning,
            stacklevel=2,
        )
    norm_sqs = artifact.probe_norm_sqs.detach().cpu().double()
    nodes = eigenvalues.clamp_min(0).sqrt()
    weights = eigenvectors[..., 0, :].square() * norm_sqs[..., None] / float(norm_sqs.shape[1])
    return nodes, weights


def _thresholds(thresholds: Sequence[float] | torch.Tensor) -> torch.Tensor:
    taus = torch.as_tensor(thresholds, dtype=torch.float64).reshape(-1)
    if torch.any(taus <= 0):
        raise ValueError("thresholds must be positive")
    return taus


def hill_count(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    thresholds: Sequence[float] | torch.Tensor,
    *,
    p: int = 4,
) -> torch.Tensor:
    """Smoothed JaSpec-LID ``sum_i 1 / (1 + (sigma_i / tau)^p)``, shape ``(N, T)``."""
    if p < 1:
        raise ValueError("p must be positive")
    taus = _thresholds(thresholds)
    ratios = nodes.double()[..., None] / taus
    return (weights.double()[..., None] / (1.0 + ratios.pow(p))).sum(dim=(1, 2))


def step_count(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    thresholds: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Quadrature estimate of the hard count ``#{i : sigma_i < tau}``, shape ``(N, T)``."""
    taus = _thresholds(thresholds)
    below = (nodes.double()[..., None] < taus).double()
    return (weights.double()[..., None] * below).sum(dim=(1, 2))
