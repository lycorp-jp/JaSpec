# JaSpec-LID

This repository contains materials developed by LY Corporation and is temporarily open-sourced for the purpose of a NeurIPS 2026 paper, [JaSpec-LID: Local Intrinsic Dimension Estimation via Jacobian Spectra of ODE-based Generative Models](https://neurips.cc/virtual/2026/poster/149602).

- **Temporary Release**: This repository is temporarily available as open-source. Therefore this repository may be turn into read-only or private anytime.
- **Attribution**: All code and materials in this repository are owned by LY Corporation.

The attribution above and the CC0 dedication below apply to LY Corporation's contributions.
See [License](#license) for the bundled third-party code.

## Project Overview

The code accompanies the paper

> Hiro Ishii and Genki Osada. **JaSpec-LID: Local Intrinsic Dimension Estimation via
> Jacobian Spectra of ODE-based Generative Models.** In *Advances in Neural Information
> Processing Systems (NeurIPS)*, 2026.

JaSpec-LID estimates the local intrinsic dimension (LID) of a data point from the
Jacobian of the vector field of an ODE-based generative model. For a diffusion model the
field is the probability flow ODE, and for a flow-matching model it is the learned
velocity. At a clean point `x` and an evaluation time `t`, the estimate is the number of
singular values of the Jacobian `J_t(x)` below a threshold `tau`. The time and the
threshold are chosen from the singular spectrum alone, by locating a gap with small
transition mass.

The repository contains

- `jaspec_lid/`, the estimator. It depends only on PyTorch and works with any
  differentiable vector field.
- `synthetic/` and `configs/synthetic/`, training and evaluation of JaSpec-LID on the
  synthetic benchmarks of the paper.
- `examples/minimal_example.py`, a self-contained example that needs no checkpoint.
- `third_party/dgm_geometry/`, files from
  [dgm_geometry](https://github.com/layer6ai-labs/dgm_geometry) used by the
  synthetic benchmarks.

### Citation

```bibtex
@inproceedings{ishii2026jaspeclid,
  title     = {{JaSpec-LID}: Local Intrinsic Dimension Estimation via {J}acobian Spectra of {ODE}-based Generative Models},
  author    = {Ishii, Hiro and Osada, Genki},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Installation and Usage

### Installation

The code was tested with Python 3.11, PyTorch 2.5.1 (CUDA 12.4) and diffusers 0.35.2.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

`jaspec_lid` itself needs only PyTorch 2.3 or later, and `pip install -e .` installs it
as a package. Run the commands below from the repository root.

### Quick start

```bash
python examples/minimal_example.py
```

The example builds a VP-SDE whose data are a mixture of two Gaussians on affine
subspaces of dimension 3 and 8 in `R^20`. Its score is known in closed form, so the
script runs on a CPU in a few seconds. It prints the selected time and threshold and
the mean absolute error (MAE) of the exact and the stochastic Lanczos estimates.

To use the estimator with your own model, wrap the model as a vector field and compute
the spectrum at the points of interest.

```python
import torch
import jaspec_lid as jl

# sde is a diffusion model with drift(x, t), diff(t) and score(x, t), such as VpSde.
# For a flow-matching model use jl.velocity_field(model) instead.
sde.eval()
sde.requires_grad_(False)  # no graph is kept for the parameters
field = jl.probability_flow_field(sde)

times = [0.001, 0.01, 0.05, 0.1]
spectra = {t: jl.singular_values(field, x, t, batch_size=16) for t in times}
thresholds = jl.threshold_grid(torch.cat(list(spectra.values())))
curves = {t: jl.exact_curves(spectra[t], thresholds, epsilon=0.2) for t in times}
choice = jl.select_operating_point(curves, ambient_dim=x.shape[1])
lid = list(curves.values())[choice["time_index"]]["lid"][:, choice["threshold_index"]]
```

`x` has shape `(N, D)`. The vector field receives flat inputs, so an image model needs a
wrapper that reshapes them (see `synthetic/networks.py`). For diffusion models the data
end is `t = 0`, and for flow matching with data at `t = 1` the times should be close
to 1.

### The estimator

**Exact path.** `singular_values` forms the dense Jacobian with forward-mode automatic
differentiation (`torch.func.jacfwd`, or one Jacobian-vector product per column with
`mode="jvp"`) and returns its singular values. `hard_count` counts the singular values
below each threshold. The cost is `D` Jacobian-vector products and one SVD per point,
which is practical for `D` up to a few thousand on a large GPU.

**Stochastic Lanczos quadrature.** `lanczos_jtj` runs `m` Lanczos steps on `J^T J` from
`K` Rademacher probes per point. Each product `J^T J v` costs one forward-mode and one
reverse-mode pass. The Ritz values approximate squared singular values, and
`ritz_nodes_and_weights` returns their square roots with the quadrature weights.
`hill_count` evaluates the smoothed count `sum_i 1 / (1 + (sigma_i / tau)^p)` and
`step_count` the quadrature estimate of the hard count. The synthetic configs use
`K = 6`, `m = 5` and `p = 4`. `lanczos_psd_audit` counts negative Ritz values. Since
`J^T J` is positive semidefinite, a material negative value points to an inconsistent
operator, and the evaluation script stops in that case.

Attention layers are evaluated with the math backend of
`scaled_dot_product_attention` in all products, because forward-mode differentiation is
not implemented for the fused kernels and `J v` and `J^T u` must come from the same
function.

**Selection of the time and threshold.** The transition mass `T(t, tau; eps)` is the
fraction of the singular values that fall in `[tau - eps, tau + eps]`, with
`eps = 0.2`. For the stochastic path the band indicator is replaced by the difference of
two Hill filters. `select_operating_point` median-smooths each transition-mass curve
over three adjacent thresholds and requires at least `minimum_side_count` singular
values on each side of the band. Among the runs of local minima that do not touch either
end of the grid and are bracketed by strictly larger values, it takes the one with the
lowest transition mass, breaking ties by the wider run and then by the earlier time, and
returns the threshold nearest the run's log-scale midpoint. When no run qualifies, it
returns the admissible global minimum and sets `used_fallback`. Ground-truth dimensions
are not part of its interface.

`oracle_operating_point` returns the grid cell with the smallest MAE against known
dimensions. It uses the ground truth, so it is a diagnostic of the grid and not an
estimate.

### Synthetic benchmarks

Each file in `configs/synthetic/vpsde` (VP-SDE) and `configs/synthetic/otcfm` (OT-CFM)
describes one column of the synthetic tables of the paper, and
`configs/synthetic/README.md` lists their settings.

| Config | Data | `D` |
|---|---|---|
| `vpsde/affine_3d_1_2_3` | affine mixture, dimensions 1, 2, 3 | 3 |
| `vpsde/idr_affine_3d_1_2_3` | image embedding of the 3D mixture | 784 |
| `vpsde/affine_100d_10_30_90`, `otcfm/affine_100d_10_30_90` | affine, 10, 30, 90 | 100 |
| `vpsde/affine_gaussian_100d_10_25_50`, `otcfm/affine_gaussian_100d_10_25_50` | affine with Gaussian density, 10, 25, 50 | 100 |
| `vpsde/squiggly_100d_10_25_50` | nonlinear, 10, 25, 50 | 100 |
| `vpsde/affine_1024d_900` | affine, 900 | 1024 |
| `vpsde/affine_1024d_10_80_200`, `otcfm/affine_1024d_10_80_200` | affine, 10, 80, 200 | 1024 |
| `vpsde/squiggly_1024d_10_80_200`, `otcfm/squiggly_1024d_10_80_200` | nonlinear, 10, 80, 200 | 1024 |
| `vpsde/affine_3072d_900` | affine, 900 | 3072 |
| `vpsde/affine_3072d_10_80_200`, `otcfm/affine_3072d_10_80_200` | affine, 10, 80, 200 | 3072 |
| `vpsde/squiggly_3072d_10_80_200` | nonlinear, 10, 80, 200 | 3072 |
| `vpsde/squiggly_3072d_900`, `otcfm/squiggly_3072d_900` | nonlinear, 900 | 3072 |

Train a model and evaluate it.

```bash
python -m synthetic.train --config configs/synthetic/vpsde/affine_100d_10_30_90.yaml \
    --out runs/vpsde_affine_100d_10_30_90
python -m synthetic.evaluate --config configs/synthetic/vpsde/affine_100d_10_30_90.yaml \
    --checkpoint runs/vpsde_affine_100d_10_30_90 --out runs/vpsde_affine_100d_10_30_90/eval --slq
```

The training data are drawn from the configured distribution with a fixed seed and, for
most configs, standardized coordinate-wise. `--seed` sets the initialization and the
training noise (default 0). Training writes checkpoints to `<out>/checkpoints` and the
final weights to `<out>/final.ckpt`. Started again with the same `--out`, it loads the
weights of the latest checkpoint and continues from that epoch. It does not restore the
optimizer state or the random state, and it refuses to continue with settings other
than those saved in `<out>/config.yaml`, except for a larger number of epochs.

The image-embedding config downloads FashionMNIST to `--data-root` (default
`datasets/`) and fits its PCA basis with `torch.pca_lowrank` under a fixed seed. To use
a saved basis instead, set `idr.basis_file` to a `torch.save` file with entries `mu` and
`U`.

Evaluation uses the first `evaluation.num_points` training points. It writes

- `results.json` with the `unsupervised` operating point chosen from transition mass
  alone and, separately, the `oracle_ground_truth` cell. It also records the resolved
  configuration and SHA-256 digests of the checkpoint and of the evaluation points.
- `grid_exact.csv` and `grid_slq.csv` with the mean estimate, MAE and transition mass of
  every time and threshold.
- `per_point_exact.csv` and `per_point_slq.csv` with the per-point estimates.
- `spectra_exact.pt` and `lanczos_slq.pt` with the raw spectra, so that other
  thresholds or selection rules can be evaluated without a GPU.

The exact path at `D = 3072` forms one `3072 x 3072` Jacobian at a time through a UNet
and needs a GPU with large memory. `--exact-batch-size` and `--slq-chunk-size` reduce
the memory use, and `--num-points` and `--data-size` shorten test runs.

The baselines of the paper's tables (ESS, LPCA, LIDL, FLIPD, NB and LHSD) are not part
of this repository.

### Tests

`python -m pytest tests` checks the estimator on cases with known spectra and runs short
training and evaluation jobs on a CPU. It takes less than a minute.

### Known limitations

- On a CPU with PyTorch 2.5.1, a forward-mode product through the diffusers UNet fails
  in group normalization unless it runs inside `vmap`. The exact path uses `vmap` and
  works, but the stochastic path does not, so the UNet configs need a GPU. MLP models and
  the minimal example run on a CPU.
- `lanczos_jtj(batch_probes=False)` divides by the Lanczos residual norm plus `1e-12` and
  does not stop early when the Krylov space is exhausted. Use `batch_probes=True` when
  `m` can exceed the dimension.

### Repository layout

```
jaspec_lid/      fields.py, jacobian.py, exact.py, slq.py, selection.py
synthetic/       config.py, datasets.py, idr.py, networks.py, flow_matching.py, train.py, evaluate.py
configs/         synthetic/vpsde/*.yaml, synthetic/otcfm/*.yaml
examples/        minimal_example.py
tests/           test_jaspec_lid.py, test_synthetic.py
third_party/     dgm_geometry/
```

## Contributions

As this project is temporarily open-sourced, we are not accepting contributions. For feedback or inquiries, please open an issue in this repository.

## License

This code is dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
You may copy, modify, and distribute it without restriction, and the authors make no warranties or guarantees regarding its use.

Bundled third-party code retains the following attributions and licenses.

- The Layer6 Labs code listed in the [dgm_geometry manifest](third_party/dgm_geometry/UPSTREAM.json)
  is distributed under the [MIT License](third_party/dgm_geometry/LICENSE).
  Copyright (c) 2024 Layer6 Labs.
- [networks.py](third_party/dgm_geometry/models/diffusions/networks.py) includes
  the `get_timestep_embedding` function from [Diffusers 0.4.0](https://github.com/huggingface/diffusers/blob/v0.4.0/src/diffusers/models/embeddings.py#L21-L61),
  renamed `_get_timestep_embedding`. Copyright 2022 The HuggingFace Team. All rights reserved.
  Its Apache License, Version 2.0 is reproduced in [NOTICE](NOTICE).
