"""JaSpec-LID on a diffusion model whose score is known in closed form.

The data are a mixture of Gaussians, each supported on an affine subspace:
component ``k`` is ``mu_k + s_k U_k z`` with ``z ~ N(0, I_{d_k})``, so its
local intrinsic dimension is ``d_k``. Under the VP-SDE every noisy marginal is
again a Gaussian mixture, and its score has a closed form. No training or
checkpoint is needed, and the script runs on a CPU in a few seconds:

    python examples/minimal_example.py

It computes the exact singular values of the probability-flow Jacobian at
the clean points for eight times, selects the time and threshold from the
transition mass alone, and compares the estimates with the true dimensions.
It then repeats the estimate with stochastic Lanczos quadrature.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jaspec_lid as jl  # noqa: E402


class GaussianSubspaceMixtureVPSDE:
    """VP-SDE with the exact score of a mixture of Gaussians on affine subspaces.

    The forward SDE is ``dx = -beta(t) x / 2 dt + sqrt(beta(t)) dW`` with
    ``beta(t) = beta_min + (beta_max - beta_min) t``, as in the experiments.
    Writing ``x_t = alpha_t x_0 + sigma_t eps``, component ``k`` becomes
    ``N(alpha_t mu_k, alpha_t^2 s_k^2 P_k + sigma_t^2 I)`` with
    ``P_k = U_k U_k^T``.
    """

    def __init__(self, dims, ambient_dim, scales, separation=10.0, seed=0, beta_min=0.1, beta_max=20.0):
        g = torch.Generator().manual_seed(seed)
        self.dims = list(dims)
        self.D = ambient_dim
        self.scales = [float(s) for s in scales]
        self.bases = [torch.linalg.qr(torch.randn(ambient_dim, d, generator=g))[0] for d in dims]
        self.means = [separation * k * torch.nn.functional.normalize(torch.randn(ambient_dim, generator=g), dim=0)
                      for k in range(len(dims))]
        self.log_weights = torch.full((len(dims),), -math.log(len(dims)))
        self.beta_min, self.beta_max = beta_min, beta_max

    def beta(self, t):
        return self.beta_min + (self.beta_max - self.beta_min) * t

    def _alpha_sigma2(self, t):
        integral = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2
        return torch.exp(-0.5 * integral), -torch.expm1(-integral)

    def drift(self, x, t):
        return -0.5 * self.beta(t)[:, None] * x

    def diff(self, t):
        return torch.sqrt(self.beta(t))

    def score(self, x, t):
        alpha, sigma2 = (v[:, None] for v in self._alpha_sigma2(t))
        log_probs, directions = [], []
        for d, s, U, mu, log_w in zip(self.dims, self.scales, self.bases, self.means, self.log_weights):
            U, mu = U.to(x), mu.to(x)
            r = x - alpha * mu
            tangent_var = alpha**2 * s**2 + sigma2
            pr = (r @ U) @ U.T
            ar = r / sigma2 + (1.0 / tangent_var - 1.0 / sigma2) * pr  # (cov)^{-1} r
            logdet = d * torch.log(tangent_var) + (self.D - d) * torch.log(sigma2)
            log_probs.append(log_w - 0.5 * (r * ar).sum(dim=-1) - 0.5 * logdet[:, 0])
            directions.append(-ar)
        weights = torch.softmax(torch.stack(log_probs), dim=0)
        return sum(w[:, None] * a for w, a in zip(weights, directions))

    def sample(self, n_per_component, seed=1):
        g = torch.Generator().manual_seed(seed)
        xs, lids = [], []
        for d, s, U, mu in zip(self.dims, self.scales, self.bases, self.means):
            z = torch.randn(n_per_component, d, generator=g)
            xs.append(mu + s * z @ U.T)
            lids.append(torch.full((n_per_component,), d))
        return torch.cat(xs), torch.cat(lids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dims", type=int, nargs="+", default=[3, 8])
    parser.add_argument("--ambient-dim", type=int, default=20)
    parser.add_argument("--points-per-component", type=int, default=100)
    args = parser.parse_args(argv)

    sde = GaussianSubspaceMixtureVPSDE(args.dims, args.ambient_dim, scales=[2.0] * len(args.dims))
    x, true_lid = sde.sample(args.points_per_component)
    field = jl.probability_flow_field(sde)
    times = torch.linspace(0.001, 0.2, 8).tolist()
    D = args.ambient_dim

    # Exact path: singular values of the dense Jacobian at every time.
    spectra = {t: jl.singular_values(field, x, t) for t in times}
    thresholds = jl.threshold_grid(torch.cat(list(spectra.values())))
    curves = {t: jl.exact_curves(spectra[t], thresholds, epsilon=0.2) for t in times}
    chosen = jl.select_operating_point(curves, ambient_dim=D)
    lid = list(curves.values())[chosen["time_index"]]["lid"][:, chosen["threshold_index"]]
    print(f"exact: t = {chosen['time']:.4f}, tau = {chosen['threshold']:.3g} "
          f"(valley from {chosen['run_threshold_low']:.3g} to {chosen['run_threshold_high']:.3g}, "
          f"transition mass {chosen['transition_mass']:.3g})")
    for d in args.dims:
        print(f"  true LID {d}: mean estimate {lid[true_lid == d].mean():.2f}")
    print(f"  MAE {(lid - true_lid).abs().mean():.3f}")

    # Scalable path: Lanczos on J^T J with K = 6 probes and m = 5 steps.
    nodes_weights = {t: jl.ritz_nodes_and_weights(jl.lanczos_jtj(field, x, t, num_probes=6, num_steps=5))
                     for t in times}
    slq_thresholds = jl.threshold_grid(
        torch.cat([n.reshape(-1) for n, _ in nodes_weights.values()]),
        weights=torch.cat([w.reshape(-1) for _, w in nodes_weights.values()]),
    )
    slq_curves = {t: jl.slq_curves(n, w, slq_thresholds, ambient_dim=D, hill_power=4)
                  for t, (n, w) in nodes_weights.items()}
    chosen = jl.select_operating_point(slq_curves, ambient_dim=D)
    lid = list(slq_curves.values())[chosen["time_index"]]["lid"][:, chosen["threshold_index"]]
    print(f"SLQ (Hill p = 4): t = {chosen['time']:.4f}, tau = {chosen['threshold']:.3g}")
    for d in args.dims:
        print(f"  true LID {d}: mean estimate {lid[true_lid == d].mean():.2f}")
    print(f"  MAE {(lid - true_lid).abs().mean():.3f}")


if __name__ == "__main__":
    main()
