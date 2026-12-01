"""Evaluate JaSpec-LID on one synthetic benchmark.

Example::

    python -m synthetic.evaluate \\
        --config configs/synthetic/vpsde/affine_100d_10_30_90.yaml \\
        --checkpoint runs/vpsde_affine_100d_10_30_90 \\
        --out runs/vpsde_affine_100d_10_30_90/eval --slq

At every evaluation time the script computes the singular values of the
Jacobian at the evaluation points (exact path) and, with ``--slq``, the
Lanczos tridiagonals of ``J^T J`` (scalable path). It writes:

* ``results.json``: for each path, the ``unsupervised`` operating point,
  chosen from transition mass alone, and the ``oracle_ground_truth`` cell,
  the grid cell with the smallest MAE. The oracle uses the true dimensions
  and is a diagnostic, not an estimate. If no threshold has enough spectral
  mass on both sides, ``unsupervised`` records the reason instead of a
  selection. The file also records the resolved configuration and SHA-256
  digests of the checkpoint and of the evaluation points;
* ``grid_exact.csv`` and ``grid_slq.csv``: mean estimate, MAE and transition
  mass of every (time, threshold) cell;
* ``per_point_exact.csv`` and ``per_point_slq.csv``: per-point estimates at
  the operating points;
* ``spectra_exact.pt`` and ``lanczos_slq.pt``: the raw spectra, for other
  thresholds or selection rules without a GPU.

The script refuses to write into a directory that already holds these files,
unless ``--overwrite`` is given. With ``--slq`` the run stops with exit status
2 if a Lanczos tridiagonal of ``J^T J`` has a material negative Ritz value
(see ``jaspec_lid.lanczos_psd_audit``), unless ``--allow-negative-ritz`` is
given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

import jaspec_lid as jl

from .config import load_config, time_grid
from .datasets import build_dataset, evaluation_points
from .networks import build_network
from .train import build_training_module

ORACLE_NOTE = (
    "oracle_ground_truth is the grid cell with the smallest MAE against the true LID. "
    "It uses the ground truth and is reported only as a diagnostic."
)
OUTPUT_FILES = (
    "results.json",
    "grid_exact.csv",
    "grid_slq.csv",
    "per_point_exact.csv",
    "per_point_slq.csv",
    "spectra_exact.pt",
    "lanczos_slq.pt",
)


def latest_checkpoint(path: str | Path) -> Path:
    """Return the checkpoint file to evaluate.

    ``path`` may be a file, or a run directory, in which case ``final.ckpt``
    is used if it exists and the latest ``epoch_<n>_*.ckpt`` otherwise.
    """
    path = Path(path)
    if path.is_file():
        return path
    if (path / "final.ckpt").is_file():
        return path / "final.ckpt"
    for directory in (path / "checkpoints", path):
        files = sorted(directory.glob("epoch_*.ckpt"), key=lambda p: int(p.name.split("_")[1]))
        if files:
            return files[-1]
    raise FileNotFoundError(f"no checkpoint under {path}")


def load_field(cfg: dict[str, Any], checkpoint: Path, device: str):
    """Load a trained model and return its vector field."""
    module = build_training_module(cfg, build_network(cfg))
    module.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    module.to(device).eval()
    module.requires_grad_(False)
    if cfg["model"] == "vpsde":
        return jl.probability_flow_field(module.sde)
    return jl.velocity_field(module.flow_matching_model)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        return _jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _mae(lid: torch.Tensor, gt: torch.Tensor) -> float:
    return float((lid.double() - gt.double()).abs().mean())


def _mae_by_true_lid(lid: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
    return {str(int(v)): _mae(lid[gt == v], gt[gt == v]) for v in torch.unique(gt)}


def _at(curves: dict[float, dict[str, torch.Tensor]], point: dict[str, Any]) -> torch.Tensor:
    return list(curves.values())[point["time_index"]]["lid"][:, point["threshold_index"]]


def summarize(curves, gt: torch.Tensor, ambient_dim: int, selection: dict[str, Any]) -> dict[str, Any]:
    """Unsupervised operating point and oracle cell for one set of curves.

    The oracle is computed independently, so it is kept even when the
    unsupervised selection finds no admissible threshold.
    """
    oracle = jl.oracle_operating_point(curves, gt)
    oracle["mae_by_true_lid"] = _mae_by_true_lid(_at(curves, oracle), gt)
    try:
        unsupervised = jl.select_operating_point(
            curves,
            ambient_dim=ambient_dim,
            minimum_side_count=float(selection.get("minimum_side_count", 1.0)),
            smoothing_radius=int(selection.get("smoothing_radius", 1)),
        )
    except RuntimeError as error:
        unsupervised = {"selected": False, "reason": str(error)}
    else:
        lid = _at(curves, unsupervised)
        unsupervised.update(selected=True, mae=_mae(lid, gt), mae_by_true_lid=_mae_by_true_lid(lid, gt))
    return {"unsupervised": unsupervised, "oracle_ground_truth": oracle}


def write_grid(path: Path, curves, gt: torch.Tensor, extra: dict[str, dict[float, torch.Tensor]] | None = None) -> None:
    """Write one row per (time, threshold) cell."""
    extra = extra or {}
    gt = gt.double()[:, None]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time", "threshold", "mean_lid", "mae", "transition_mass", "lower_spectral_mass", "upper_spectral_mass"]
            + [f"{name}_{col}" for name in extra for col in ("mean_lid", "mae")]
        )
        for t, c in curves.items():
            transition = c.get("transition_spectral_mass", c["transition_mass"])
            mae = (c["lid"] - gt).abs().mean(dim=0)
            extra_mae = {name: (v[t] - gt).abs().mean(dim=0) for name, v in extra.items()}
            for i, tau in enumerate(c["thresholds"].tolist()):
                row = [t, tau, float(c["mean_lid"][i]), float(mae[i]), float(transition[i]),
                       float(c["lower_spectral_mass"][i]), float(c["upper_spectral_mass"][i])]
                for name, v in extra.items():
                    row += [float(v[t][:, i].mean()), float(extra_mae[name][i])]
                writer.writerow(row)


def write_per_point(path: Path, gt: torch.Tensor, columns: dict[str, torch.Tensor]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "true_lid", *columns])
        for i in range(gt.numel()):
            writer.writerow([i, int(gt[i]), *(float(v[i]) for v in columns.values())])


def run_exact(field, x, gt, times, cfg, device, out: Path) -> dict[str, Any]:
    exact = cfg["evaluation"].get("exact", {})
    selection = cfg["evaluation"].get("selection", {})
    spectra, seconds = {}, {}
    for t in times:
        start = time.time()
        spectra[t] = jl.singular_values(
            field, x, t,
            batch_size=exact.get("batch_size"),
            mode=exact.get("jacobian_mode", "jacfwd"),
            device=device,
        )
        seconds[t] = round(time.time() - start, 2)
        print(f"[exact] t={t:.6g}: {seconds[t]} s", flush=True)
    torch.save(
        {"times": times, "singular_values": torch.stack([spectra[t] for t in times]), "true_lid": gt},
        out / "spectra_exact.pt",
    )
    thresholds = jl.threshold_grid(
        torch.cat(list(spectra.values())), num_thresholds=int(selection.get("num_thresholds", 81))
    )
    curves = {
        t: jl.exact_curves(
            spectra[t], thresholds,
            epsilon=float(selection.get("epsilon", 0.2)),
            band=selection.get("band", "absolute"),
        )
        for t in times
    }
    write_grid(out / "grid_exact.csv", curves, gt)
    summary = summarize(curves, gt, x.shape[1], selection)
    columns = {"oracle_ground_truth": _at(curves, summary["oracle_ground_truth"])}
    if summary["unsupervised"]["selected"]:
        columns = {"unsupervised": _at(curves, summary["unsupervised"]), **columns}
    write_per_point(out / "per_point_exact.csv", gt, columns)
    return {
        "filter": "step (hard count)",
        "thresholds": {"num": thresholds.numel(), "min": float(thresholds[0]), "max": float(thresholds[-1])},
        "seconds_per_time": seconds,
        **summary,
    }


def run_slq(field, x, gt, times, cfg, device, out: Path, allow_negative_ritz: bool) -> dict[str, Any]:
    slq = cfg["evaluation"].get("slq", {})
    selection = cfg["evaluation"].get("selection", {})
    tolerance = float(slq.get("psd_relative_tolerance", 1e-4))
    settings = {
        "num_probes": int(slq.get("num_probes", 6)),
        "num_steps": int(slq.get("num_steps", 5)),
        "seed": int(slq.get("seed", 42)),
        "batch_probes": bool(slq.get("batch_probes", True)),
        "chunk_size": slq.get("chunk_size"),
    }
    artifacts, audits, seconds = {}, {}, {}
    for t in times:
        start = time.time()
        artifacts[t] = jl.lanczos_jtj(field, x, t, device=device, **settings)
        audits[t] = jl.lanczos_psd_audit(artifacts[t], relative_tolerance=tolerance)
        seconds[t] = round(time.time() - start, 2)
        print(f"[slq] t={t:.6g}: {seconds[t]} s, material negative Ritz values: "
              f"{audits[t]['material_negative_ritz_values']}", flush=True)
    torch.save(
        {"times": times, "settings": settings, "true_lid": gt,
         "alphas": torch.stack([artifacts[t].alphas for t in times]),
         "betas": torch.stack([artifacts[t].betas for t in times]),
         "probe_norm_sqs": torch.stack([artifacts[t].probe_norm_sqs for t in times])},
        out / "lanczos_slq.pt",
    )
    result: dict[str, Any] = {"lanczos": settings, "psd_audit": audits, "seconds_per_time": seconds}
    if any(a["material_negative_ritz_values"] > 0 for a in audits.values()) and not allow_negative_ritz:
        result["accepted"] = False
        return result
    result["accepted"] = True

    p = int(selection.get("hill_power", 4))
    nodes_weights = {t: jl.ritz_nodes_and_weights(artifacts[t], relative_tolerance=tolerance) for t in times}
    thresholds = jl.threshold_grid(
        torch.cat([n.reshape(-1) for n, _ in nodes_weights.values()]),
        weights=torch.cat([w.reshape(-1) for _, w in nodes_weights.values()]),
        num_thresholds=int(selection.get("num_thresholds", 81)),
    )
    curves = {
        t: jl.slq_curves(
            n, w, thresholds, ambient_dim=x.shape[1], hill_power=p,
            epsilon=float(selection.get("epsilon", 0.2)), band=selection.get("band", "absolute"),
        )
        for t, (n, w) in nodes_weights.items()
    }
    step = {t: jl.step_count(n, w, thresholds) for t, (n, w) in nodes_weights.items()}
    step_curves = {t: {**c, "lid": step[t], "mean_lid": step[t].mean(dim=0)} for t, c in curves.items()}
    write_grid(out / "grid_slq.csv", curves, gt, extra={"step": step})

    # The operating point depends only on the transition mass, so both filters share it.
    summary = summarize(curves, gt, x.shape[1], selection)
    oracle_step = jl.oracle_operating_point(step_curves, gt)
    oracle_step["mae_by_true_lid"] = _mae_by_true_lid(_at(step_curves, oracle_step), gt)
    unsupervised = summary["unsupervised"]
    if unsupervised["selected"]:
        hill_lid, step_lid = _at(curves, unsupervised), _at(step_curves, unsupervised)
        unsupervised["step"] = {"mae": _mae(step_lid, gt), "mae_by_true_lid": _mae_by_true_lid(step_lid, gt),
                                "mean_lid": float(step_lid.mean())}
        write_per_point(out / "per_point_slq.csv", gt,
                        {"unsupervised_hill": hill_lid, "unsupervised_step": step_lid})
    result.update(
        filter=f"Hill p={p} for mae and mean_lid; step for the 'step' entries",
        thresholds={"num": thresholds.numel(), "min": float(thresholds[0]), "max": float(thresholds[-1])},
        unsupervised=unsupervised,
        oracle_ground_truth={"hill": summary["oracle_ground_truth"], "step": oracle_step},
    )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="run directory or checkpoint file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                        help="run the exact path (default: on)")
    parser.add_argument("--slq", action="store_true", help="also run the SLQ path")
    parser.add_argument("--allow-negative-ritz", action="store_true",
                        help="continue the SLQ path despite material negative Ritz values")
    parser.add_argument("--overwrite", action="store_true", help="replace earlier results in --out")
    parser.add_argument("--num-points", type=int, default=None, help="override evaluation.num_points")
    parser.add_argument("--data-size", type=int, default=None, help="override data.size, for quick tests")
    parser.add_argument("--exact-batch-size", type=int, default=None,
                        help="override evaluation.exact.batch_size, to fit a smaller GPU")
    parser.add_argument("--slq-chunk-size", type=int, default=None,
                        help="override evaluation.slq.chunk_size, to fit a smaller GPU")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.data_size is not None:
        cfg["data"]["size"] = args.data_size
    if args.num_points is not None:
        cfg["evaluation"]["num_points"] = args.num_points
    if args.exact_batch_size is not None:
        cfg["evaluation"].setdefault("exact", {})["batch_size"] = args.exact_batch_size
    if args.slq_chunk_size is not None:
        cfg["evaluation"].setdefault("slq", {})["chunk_size"] = args.slq_chunk_size
    out = Path(args.out)
    existing = [name for name in OUTPUT_FILES if (out / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{out} already holds {existing}; use another --out or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    for name in existing:
        (out / name).unlink()

    x_train, lid_train = build_dataset(cfg, args.data_root)
    x, gt = evaluation_points(x_train, lid_train, int(cfg["evaluation"]["num_points"]))
    del x_train, lid_train
    checkpoint = latest_checkpoint(args.checkpoint)
    field = load_field(cfg, checkpoint, args.device)
    times = time_grid(cfg)
    results: dict[str, Any] = {
        "config_file": str(args.config),
        "resolved_config": cfg,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "evaluation_points_sha256": sha256_tensor(x),
        "true_lid_sha256": sha256_tensor(gt),
        "num_points": int(x.shape[0]),
        "ambient_dim": int(x.shape[1]),
        "true_lid_counts": {str(int(v)): int((gt == v).sum()) for v in torch.unique(gt)},
        "times": times,
        "allow_negative_ritz": bool(args.allow_negative_ritz),
        "device": str(args.device),
        "device_name": torch.cuda.get_device_name() if str(args.device).startswith("cuda") else platform.processor(),
        "torch": torch.__version__,
        "note": ORACLE_NOTE,
    }
    if args.exact:
        results["exact"] = run_exact(field, x, gt, times, cfg, args.device, out)
    if args.slq:
        results["slq"] = run_slq(field, x, gt, times, cfg, args.device, out, args.allow_negative_ritz)
    (out / "results.json").write_text(json.dumps(_jsonable(results), indent=2) + "\n")

    for path in ("exact", "slq"):
        if path not in results or "oracle_ground_truth" not in results[path]:
            continue
        u, o = results[path]["unsupervised"], results[path]["oracle_ground_truth"]
        o = o.get("hill", o)
        if u["selected"]:
            chosen = (f"t={u['time']:.6g} tau={u['threshold']:.4g} MAE={u['mae']:.4f} "
                      f"({u['selection_basis']})")
        else:
            chosen = f"no selection ({u['reason']})"
        print(f"[{path}] unsupervised: {chosen}; oracle (uses ground truth): MAE={o['mae']:.4f}")
    if args.slq and not results["slq"]["accepted"]:
        print("[slq] stopped: material negative Ritz values (see psd_audit in results.json); "
              "rerun with --allow-negative-ritz to continue", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
