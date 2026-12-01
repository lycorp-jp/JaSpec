"""Image embedding of a low-dimensional distribution (IDR benchmark).

A point ``x`` in ``R^d`` is mapped to the ``28 x 28`` image
``mu + phi(x) U^T``. The columns of ``U`` are the leading principal
directions of FashionMNIST training images of one class and ``mu`` is their
mean. ``phi(x)`` stacks random Fourier features ``sin(W x + b)`` and
``cos(W x + b)`` and the two terms ``1`` and ``mean(x^2)``, padded with zeros
to the number of columns of ``U``. Pixel values are clipped to ``[0, 1]``.
Each image keeps the dimension label (``lid``) and the component index
(``idx``) of its base point.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from . import DGM_GEOMETRY  # noqa: F401
from data.distributions.lid_base import LIDDistribution


@torch.no_grad()
def fit_fmnist_pca(
    root: str | Path,
    *,
    n_samples: int = 5000,
    target_class: int = 7,
    k: int = 64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean image and the leading ``k`` principal directions.

    ``n_samples`` training images of ``target_class`` are drawn with ``seed``
    and passed to ``torch.pca_lowrank``, whose random sketch is drawn under
    the same seed. FashionMNIST is downloaded to ``root`` if needed.

    Returns:
        ``(mu, U)`` with shapes ``(784,)`` and ``(784, k)``.
    """
    from torchvision import datasets, transforms

    ds = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=transforms.ToTensor())
    generator = torch.Generator().manual_seed(int(seed))
    idxs = (ds.targets == int(target_class)).nonzero(as_tuple=True)[0]
    n = min(int(n_samples), idxs.numel())
    perm = torch.randperm(idxs.numel(), generator=generator)[:n]
    images = torch.stack([ds[i][0].view(-1) for i in idxs[perm].tolist()], dim=0)
    mu = images.mean(dim=0)
    with torch.random.fork_rng():
        torch.manual_seed(int(seed))
        _, _, v = torch.pca_lowrank(images - mu, q=k)
    return mu, v[:, :k].contiguous()


class IDREmbedding(LIDDistribution):
    """Embed samples of ``base`` into image space.

    Args:
        base: Low-dimensional distribution with ``sample(shape, return_dict,
            seed)`` returning ``samples``, ``lid`` and ``idx``.
        mu: Mean image, shape ``(C * H * W,)``.
        U: Image basis, shape ``(C * H * W, K)``.
        rff_dim: Number of random Fourier features. ``2 * rff_dim +
            bias_terms`` must not exceed ``K``.
        sigma: Scale of the random frequencies, ``W ~ N(0, 1 / sigma^2)``.
        bias_terms: ``0``, ``1`` (constant) or ``2`` (constant and
            ``mean(x^2)``).
        out_shape: Image shape ``(C, H, W)``.
        clamp01: Clip pixel values to ``[0, 1]``.
        seed: Seed of ``W`` and ``b``.
    """

    def __init__(
        self,
        base: LIDDistribution,
        mu: torch.Tensor,
        U: torch.Tensor,
        *,
        rff_dim: int = 31,
        sigma: float = 5.0,
        bias_terms: int = 2,
        out_shape: tuple[int, int, int] = (1, 28, 28),
        clamp01: bool = True,
        seed: int = 1234,
    ):
        if mu.ndim != 1 or mu.numel() != math.prod(out_shape):
            raise ValueError("mu must be a flat image of shape out_shape")
        if U.ndim != 2 or U.shape[0] != mu.numel():
            raise ValueError("U must have shape (pixels, K)")
        if 2 * rff_dim + bias_terms > U.shape[1]:
            raise ValueError("U has too few columns for the requested features")
        self.base = base
        self.mu = mu.float()
        self.U = U.float()
        self.K = U.shape[1]
        self.rff_dim = int(rff_dim)
        self.sigma = float(sigma)
        self.bias_terms = int(bias_terms)
        self.out_shape = tuple(out_shape)
        self.clamp01 = clamp01
        self._rng = torch.Generator().manual_seed(int(seed))
        self.W: torch.Tensor | None = None
        self.b: torch.Tensor | None = None

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        n, d = x.shape
        if self.W is None or self.W.shape[1] != d:
            self.W = torch.randn(self.rff_dim, d, generator=self._rng, dtype=x.dtype) / self.sigma
            self.b = torch.rand(self.rff_dim, generator=self._rng, dtype=x.dtype) * (2.0 * math.pi)
        proj = F.linear(x, self.W.to(x.device)) + self.b.to(x.device)
        feats = [torch.sin(proj), torch.cos(proj)]
        if self.bias_terms >= 1:
            feats.append(torch.ones(n, 1, device=x.device, dtype=x.dtype))
        if self.bias_terms >= 2:
            feats.append(x.pow(2).mean(dim=1, keepdim=True))
        phi = torch.cat(feats, dim=1)
        if phi.shape[1] < self.K:
            phi = torch.cat([phi, torch.zeros(n, self.K - phi.shape[1], device=x.device, dtype=x.dtype)], dim=1)
        return phi

    @torch.no_grad()
    def sample(self, sample_shape, return_dict: bool = False, seed: int | None = None):
        ret = self.base.sample(sample_shape, return_dict=True, seed=seed)
        x = ret["samples"].float()
        images = self.mu.unsqueeze(0) + self._features(x) @ self.U.t()
        images = images.view(x.shape[0], *self.out_shape)
        if self.clamp01:
            images = images.clamp_(0.0, 1.0)
        if return_dict:
            return {"samples": images, "lid": ret["lid"].long(), "idx": ret["idx"].long()}
        return images
