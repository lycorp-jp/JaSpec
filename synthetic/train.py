"""Train the generative model of one synthetic benchmark.

Example::

    python -m synthetic.train \\
        --config configs/synthetic/vpsde/affine_100d_10_30_90.yaml \\
        --out runs/vpsde_affine_100d_10_30_90

Checkpoints are written to ``<out>/checkpoints`` by the lightweight trainer of
dgm_geometry, and the weights after the last epoch to ``<out>/final.ckpt``.
Started again with the same ``--out``, the trainer loads the weights of the
latest checkpoint and continues from that epoch. It does not restore the
optimizer state or the random state, so a resumed run is not identical to an
uninterrupted one. The settings of a resumed run must match the saved
``<out>/config.yaml``; only ``training.epochs`` may be increased.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from . import DGM_GEOMETRY  # noqa: F401
from models.diffusions.sdes import VpSde
from models.diffusions.training import LightningDiffusion
from models.training import LightweightTrainer

from .config import load_config
from .datasets import build_dataset
from .flow_matching import LightningFlowMatching, OTFlowMatchingModel
from .networks import build_network


def build_training_module(cfg: dict[str, Any], network: nn.Module) -> nn.Module:
    """Wrap ``network`` in the VP-SDE or flow-matching training module."""
    optim = partial(torch.optim.Adam, lr=float(cfg["training"]["lr"]))
    if cfg["model"] == "vpsde":
        sde_cfg = cfg.get("sde", {})
        sde = VpSde(
            score_net=network,
            beta_min=float(sde_cfg.get("beta_min", 0.1)),
            beta_max=float(sde_cfg.get("beta_max", 20.0)),
        )
        return LightningDiffusion(sde=sde, optim_partial=optim)
    return LightningFlowMatching(OTFlowMatchingModel(network), optim_partial=optim)


def check_resume(out: Path, cfg: dict[str, Any], seed: int) -> None:
    """Refuse to continue a run in ``out`` with different settings.

    Everything except ``training.epochs`` must equal the saved configuration,
    and ``training.epochs`` may only grow.
    """
    saved_path = out / "config.yaml"
    if not saved_path.exists():
        if (out / "checkpoints").exists() and any((out / "checkpoints").glob("epoch_*.ckpt")):
            raise SystemExit(f"{out} has checkpoints but no config.yaml; use a new --out")
        return
    saved = yaml.safe_load(saved_path.read_text())
    a = {**saved, "training": {k: v for k, v in saved["training"].items() if k != "epochs"}}
    b = {**cfg, "training": {k: v for k, v in cfg["training"].items() if k != "epochs"}}
    if a != b:
        raise SystemExit(f"the settings differ from {saved_path}; use a new --out for a different run")
    if int(cfg["training"]["epochs"]) < int(saved["training"]["epochs"]):
        raise SystemExit("training.epochs is smaller than in the saved run; use a new --out")
    seed_path = out / "seed.txt"
    if seed_path.exists() and int(seed_path.read_text()) != seed:
        raise SystemExit(f"--seed differs from the saved run ({seed_path.read_text().strip()}); use a new --out")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file in configs/synthetic")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0, help="seed of the initialization and the training noise")
    parser.add_argument("--data-root", default="datasets", help="download directory for FashionMNIST (IDR only)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs, for quick tests")
    parser.add_argument("--data-size", type=int, default=None, help="override data.size, for quick tests")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.data_size is not None:
        cfg["data"]["size"] = args.data_size
    out = Path(args.out)
    check_resume(out, cfg, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "seed.txt").write_text(f"{args.seed}\n")

    start = time.time()
    x, _ = build_dataset(cfg, args.data_root)
    torch.manual_seed(args.seed)
    module = build_training_module(cfg, build_network(cfg))
    training = cfg["training"]
    loader = DataLoader(
        x,
        batch_size=int(training["batch_size"]),
        shuffle=bool(training.get("shuffle", True)),
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
    )
    trainer = LightweightTrainer(
        max_epochs=int(training["epochs"]),
        device=args.device,
        num_checkpoints=int(training.get("num_checkpoints", 5)),
    )
    trainer.fit(model=module, train_dataloader=loader, ckpt_path=str(out / "checkpoints"))
    torch.save(module.state_dict(), out / "final.ckpt")

    info = {
        "config": str(args.config),
        "seed": args.seed,
        "device": str(args.device),
        "device_name": torch.cuda.get_device_name() if str(args.device).startswith("cuda") else platform.processor(),
        "torch": torch.__version__,
        "training_points": int(x.shape[0]),
        "ambient_dim": int(x.shape[1]),
        "parameters": int(sum(p.numel() for p in module.parameters())),
        "wall_time_seconds": round(time.time() - start, 1),
    }
    (out / "train_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
