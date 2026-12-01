"""Tests of the estimator package. They run on a CPU in a few seconds."""

import inspect
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

import jaspec_lid as jl  # noqa: E402
from minimal_example import GaussianSubspaceMixtureVPSDE  # noqa: E402


def linear_field(A):
    return lambda x, t: x @ A.T


def mlp_field(dim=6, seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(dim + 1, 32), torch.nn.Tanh(), torch.nn.Linear(32, dim)).to(dtype)
    net.requires_grad_(False)

    def field(x, t):
        t = torch.as_tensor(t, dtype=x.dtype).reshape(()).expand(x.shape[0], 1)
        return net(torch.cat([x, t], dim=1))

    return field


def test_singular_values_not_eigenvalues():
    # J = [[0, 2], [0, 0]] has eigenvalues (0, 0) and singular values (2, 0).
    field = linear_field(torch.tensor([[0.0, 2.0], [0.0, 0.0]]))
    x = torch.randn(3, 2)
    sv = jl.singular_values(field, x, 0.5)
    assert torch.allclose(sv, torch.tensor([2.0, 0.0]).expand(3, 2))
    assert jl.hard_count(sv, [1.0]).flatten().tolist() == [1.0, 1.0, 1.0]
    for batch_probes in (True, False):
        art = jl.lanczos_jtj(field, x, 0.5, num_probes=4, num_steps=2, batch_probes=batch_probes)
        nodes, weights = jl.ritz_nodes_and_weights(art)
        assert torch.allclose(jl.step_count(nodes, weights, [1.0]), torch.ones(3, 1, dtype=torch.float64))
        expected = 1.0 + 1.0 / (1.0 + 2.0**4)
        assert torch.allclose(jl.hill_count(nodes, weights, [1.0], p=4), torch.full((3, 1), expected, dtype=torch.float64))


def test_lanczos_stops_when_krylov_space_is_exhausted():
    field = linear_field(torch.tensor([[0.0, 2.0], [0.0, 0.0]]))
    art = jl.lanczos_jtj(field, torch.randn(2, 2), 0.1, num_probes=3, num_steps=5, batch_probes=True)
    nodes, weights = jl.ritz_nodes_and_weights(art)
    assert torch.isfinite(nodes).all() and torch.isfinite(weights).all()
    assert torch.allclose(jl.step_count(nodes, weights, [1.0]), torch.ones(2, 1, dtype=torch.float64))


def test_products_match_dense_jacobian():
    field = mlp_field()
    x, v = torch.randn(5, 6), torch.randn(5, 6)
    J = jl.full_jacobian(field, x, 0.3)
    assert torch.allclose(jl.full_jacobian(field, x, 0.3, mode="jvp"), J, atol=1e-6)
    assert torch.allclose(jl.jvp(field, x, 0.3, v), torch.einsum("nij,nj->ni", J, v), atol=1e-5)
    assert torch.allclose(jl.vjp(field, x, 0.3, v), torch.einsum("nji,nj->ni", J, v), atol=1e-5)
    jtj = torch.einsum("nki,nkj->nij", J, J)
    assert torch.allclose(jl.jtj_matvec(field, x, 0.3, v), torch.einsum("nij,nj->ni", jtj, v), atol=1e-4)


def test_vjp_of_a_constant_field_is_zero():
    x = torch.randn(4, 3)
    assert torch.equal(jl.vjp(lambda x, t: torch.zeros_like(x), x, 0.1, torch.randn(4, 3)), torch.zeros(4, 3))


def test_fields_reject_ambiguous_times():
    class Dummy:
        def drift(self, x, t):
            return -x

        def diff(self, t):
            return torch.ones_like(t)

        def score(self, x, t):
            return -x

    field = jl.probability_flow_field(Dummy())
    x = torch.randn(3, 2)
    field(x, 0.1)
    field(x, torch.tensor([0.1]))
    with pytest.raises(ValueError):
        field(x, torch.tensor([0.1, 0.2, 0.3]))
    velocity = jl.velocity_field(lambda x, t: x * t[:, None])
    assert torch.allclose(velocity(x, 0.5), 0.5 * x)
    with pytest.raises(ValueError):
        velocity(x, torch.tensor([0.1, 0.2]))


def test_lanczos_quadrature_is_exact_with_a_full_krylov_space():
    dim = 6
    field = mlp_field(dim, dtype=torch.float64)
    x = torch.randn(3, dim, dtype=torch.float64)
    art = jl.lanczos_jtj(field, x, 0.2, num_probes=2, num_steps=dim, seed=7)
    probes = jl.slq.rademacher_probes(3, 2, dim, seed=7, device=x.device, dtype=x.dtype)
    J = jl.full_jacobian(field, x, 0.2)
    evals, evecs = torch.linalg.eigh(torch.einsum("nki,nkj->nij", J, J))
    sv = evals.clamp_min(0).sqrt()
    tau = float(sv.median())
    g = 1.0 / (1.0 + (sv / tau) ** 4)
    coeff = torch.einsum("nij,nkj->nki", evecs.transpose(1, 2), probes)  # (n, k, dim)
    dense = (coeff.square() * g[:, None, :]).sum(-1).mean(dim=1)
    nodes, weights = jl.ritz_nodes_and_weights(art)
    assert torch.allclose(jl.hill_count(nodes, weights, [tau], p=4)[:, 0], dense, rtol=1e-6)


def test_probability_flow_jacobian_of_the_gaussian_example():
    sde = GaussianSubspaceMixtureVPSDE([2], ambient_dim=5, scales=[2.0], seed=3)
    x, _ = sde.sample(4)
    t = 0.05
    tt = torch.tensor(t)
    alpha, sigma2 = sde._alpha_sigma2(tt)
    beta = sde.beta(tt)
    tangent = abs(0.5 * beta * (1.0 / (alpha**2 * 4.0 + sigma2) - 1.0))
    normal = 0.5 * beta * (1.0 / sigma2 - 1.0)
    expected = torch.tensor([normal] * 3 + [tangent] * 2, dtype=torch.float32)
    sv = jl.singular_values(jl.probability_flow_field(sde), x, t)
    assert torch.allclose(sv, expected.expand(4, 5), rtol=1e-4)


def gap_spectra(n=40, dims=(3, 8), D=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows, lids = [], []
    for i in range(n):
        d = dims[i % len(dims)]
        small = 0.01 + 0.05 * torch.rand(d, generator=g)
        large = 40.0 + 20.0 * torch.rand(D - d, generator=g)
        rows.append(torch.cat([large, small]))
        lids.append(d)
    return torch.stack(rows), torch.tensor(lids)


def test_selection_lands_in_the_gap_without_labels():
    assert not any("lid" in name or "truth" in name for name in inspect.signature(jl.select_operating_point).parameters)
    sv, lid = gap_spectra()
    taus = jl.threshold_grid(sv)
    curves = {0.01: jl.exact_curves(sv, taus), 0.05: jl.exact_curves(sv * 2.0, taus)}
    chosen = jl.select_operating_point(curves, ambient_dim=20)
    assert chosen["selection_basis"] == "bracketed_valley" and not chosen["used_fallback"]
    assert 0.06 < chosen["threshold"] < 40.0
    estimate = list(curves.values())[chosen["time_index"]]["lid"][:, chosen["threshold_index"]]
    assert torch.equal(estimate, lid.double())
    oracle = jl.oracle_operating_point(curves, lid)
    assert oracle["mae"] == 0.0 and oracle["selection_basis"] == "oracle_ground_truth"


def test_selection_fallback_is_flagged_and_json_safe():
    # Transition mass that decreases along the whole grid has no bracketed valley.
    n = 15
    curves = {
        0.1: {
            "thresholds": torch.logspace(-1, 1, n, dtype=torch.float64),
            "mean_lid": torch.linspace(1, 10, n, dtype=torch.float64),
            "transition_mass": torch.linspace(0.5, 0.1, n, dtype=torch.float64),
            "lower_spectral_mass": torch.full((n,), 0.4, dtype=torch.float64),
            "upper_spectral_mass": torch.full((n,), 0.4, dtype=torch.float64),
        }
    }
    chosen = jl.select_operating_point(curves, ambient_dim=20)
    assert chosen["used_fallback"] and chosen["selection_basis"] == "admissible_global_minimum"
    assert chosen["threshold_index"] == n - 2  # the last cell that the median filter keeps
    json.dumps(chosen, allow_nan=False)
    with pytest.raises(RuntimeError):
        jl.select_operating_point(curves, ambient_dim=20, allow_fallback=False)


def test_material_negative_ritz_values_are_reported():
    art = jl.LanczosArtifact(
        alphas=torch.tensor([[[1.0, -0.5]]]), betas=torch.tensor([[[0.0]]]), probe_norm_sqs=torch.tensor([[2.0]])
    )
    audit = jl.lanczos_psd_audit(art)
    assert audit["material_negative_ritz_values"] == 1
    with pytest.warns(RuntimeWarning):
        jl.ritz_nodes_and_weights(art)
    bad = jl.LanczosArtifact(alphas=torch.tensor([[[math.nan]]]), betas=torch.zeros(1, 1, 0),
                             probe_norm_sqs=torch.ones(1, 1))
    with pytest.raises(ValueError):
        jl.ritz_nodes_and_weights(bad)


def test_import_does_not_load_training_dependencies():
    import subprocess

    code = "import sys, jaspec_lid; print(any(m in sys.modules for m in ('diffusers', 'lightning', 'models', 'data')))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
