# Files from dgm_geometry

This directory holds files from
[layer6ai-labs/dgm_geometry](https://github.com/layer6ai-labs/dgm_geometry) at commit
`3e4481c3125098de128ffa4b78b299b41675463e`, released under the MIT license
(Copyright (c) 2024 Layer6 Labs). The license text is in [LICENSE](LICENSE).

The synthetic benchmarks use them for the manifold mixtures, the VP-SDE, the score
networks and the training loop. The paths are those of the upstream repository, so the
files import each other unchanged. `synthetic/__init__.py` adds this directory to
`sys.path`.

- The files listed under `unchanged_files` in [UPSTREAM.json](UPSTREAM.json) are
  byte-identical to the upstream commit; the manifest records their git blob SHA-1, and
  `tests/test_synthetic.py` checks them.
- The package initializers listed under `reduced_initializers` replace the upstream ones.
  They import only the modules kept here, so that importing a module does not pull in the
  rest of the upstream repository.
- `README.md` and `UPSTREAM.json` were added for this release.
