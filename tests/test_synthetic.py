"""Tests of the synthetic benchmark code. They run on a CPU in under a minute."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthetic import evaluate, train  # noqa: E402
from synthetic.config import load_config, time_grid  # noqa: E402

CONFIGS = sorted((ROOT / "configs" / "synthetic").glob("*/*.yaml"))


def test_configs_load():
    assert len(CONFIGS) == 18
    assert sum(c.parent.name == "vpsde" for c in CONFIGS) == 12
    for path in CONFIGS:
        cfg = load_config(path)
        assert cfg["name"] == f"{path.parent.name}_{path.stem}"
        assert cfg["model"] == path.parent.name


def test_configs_use_the_settings_of_the_paper():
    vp_grid = [0.001 + i * (0.2 - 0.001) / 7 for i in range(8)]
    ot_grid = [0.8, 0.8284, 0.8569, 0.8853, 0.9137, 0.9421, 0.9706, 0.999]
    for path in CONFIGS:
        cfg = load_config(path)
        ev, data = cfg["evaluation"], cfg["data"]
        assert ev["num_points"] == 500, path
        assert (ev["slq"]["num_probes"], ev["slq"]["num_steps"], ev["selection"]["hill_power"]) == (6, 5, 4), path
        assert (ev["selection"]["epsilon"], ev["selection"]["band"]) == (0.2, "absolute"), path
        grid = time_grid(cfg)
        if cfg["model"] == "otcfm":
            assert [round(t, 4) for t in grid] == ot_grid, path
        else:
            assert grid == pytest.approx(vp_grid), path
            assert cfg["sde"] == {"beta_min": 0.1, "beta_max": 20.0}, path
        if data["distribution"] == "idr":
            idr = data["idr"]
            assert data["base"]["kwargs"]["distance_between_modes"] == 10, path
            assert (idr["target_class"], idr["k"], idr["rff_dim"], idr["sigma"], idr["bias_terms"]) == (7, 64, 31, 5.0, 2)
            continue
        kw = data["kwargs"]
        assert kw["distance_between_modes"] == 10, path
        if data["distribution"] == "affine":
            assert data["size"] == 500000 and data["standardize"], path
        else:
            assert (kw["frequency"], kw["kappa_control"], kw["n_transforms"]) == (10.0, 1.0e-4, 5), path
            expected_size = {1024: 50000, 3072: 5000}.get(kw["ambient_dim"])
            if expected_size is not None:
                assert data["size"] == expected_size, path


def test_vendored_files_are_unchanged():
    base = ROOT / "third_party" / "dgm_geometry"
    manifest = json.loads((base / "UPSTREAM.json").read_text())
    listed = set()
    for entry in manifest["unchanged_files"]:
        data = (base / entry["path"]).read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry["git_blob_sha1"], entry["path"]
        listed.add(entry["path"])
    listed.update(manifest["reduced_initializers"])
    listed.update({"UPSTREAM.json", "README.md"})
    present = {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert present == listed


def tiny_config(tmp_path, model):
    cfg = {
        "name": f"tiny_{model}",
        "model": model,
        "data": {
            "distribution": "affine",
            "kwargs": {"manifold_dims": [1, 3], "ambient_dim": 5, "sample_distr": "uniform",
                       "affine_projection_type": "random-rotation", "seed": 111, "distance_between_modes": 10},
            "size": 600,
            "seed": 42,
            "standardize": True,
        },
        "network": {"type": "mlp_unet", "data_dim": 5, "hidden_sizes": [32, 32], "time_embedding_dim": 8},
        "training": {"epochs": 2, "batch_size": 200, "shuffle": True, "lr": 1.0e-3, "num_checkpoints": 2},
        "evaluation": {
            "num_points": 40,
            "times": {"start": 0.01, "stop": 0.1, "num": 3, "mirror": model == "otcfm"},
            "exact": {"batch_size": 20, "jacobian_mode": "jacfwd"},
            "slq": {"num_probes": 2, "num_steps": 3, "seed": 42, "batch_probes": True, "chunk_size": 16},
            "selection": {"epsilon": 0.2, "band": "absolute", "num_thresholds": 21, "minimum_side_count": 1.0,
                          "smoothing_radius": 1, "hill_power": 4},
        },
    }
    path = tmp_path / f"{model}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("model", ["vpsde", "otcfm"])
def test_train_and_evaluate(tmp_path, model):
    config = tiny_config(tmp_path, model)
    run = tmp_path / "run"
    train.main(["--config", str(config), "--out", str(run), "--device", "cpu"])
    assert (run / "final.ckpt").exists()
    with pytest.raises(SystemExit):
        train.main(["--config", str(config), "--out", str(run), "--device", "cpu", "--data-size", "500"])

    out = tmp_path / "eval"
    args = ["--config", str(config), "--checkpoint", str(run), "--out", str(out), "--device", "cpu", "--slq",
            "--allow-negative-ritz"]
    evaluate.main(args)
    results = json.loads((out / "results.json").read_text())
    for path in ("exact", "slq"):
        assert "oracle_ground_truth" in results[path]
        assert "selected" in results[path]["unsupervised"]
    assert results["resolved_config"]["data"]["size"] == 600
    assert len(results["checkpoint_sha256"]) == 64
    assert (out / "grid_exact.csv").read_text().count("\n") == 1 + 3 * 21
    spectra = torch.load(out / "spectra_exact.pt", weights_only=True)
    assert spectra["singular_values"].shape == (3, 40, 5)
    with pytest.raises(SystemExit):
        evaluate.main(args)
    evaluate.main(args + ["--overwrite"])
