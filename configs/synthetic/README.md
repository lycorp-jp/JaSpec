# Synthetic benchmark configurations

One file per column of the synthetic tables of the paper. `vpsde/` holds the VP-SDE
models (Tables 1 and 2, and Table 7 for `D = 3` and the image embedding) and `otcfm/`
the OT-CFM models (Table 3).

| Config | Dimensions | `D` | Network | Training points | Batch | Epochs | Evaluation points | Times | SLQ `K`, `m` |
|---|---|---|---|---|---|---|---|---|---|
| `vpsde/affine_100d_10_30_90` | 10+30+90 | 100 | UNet 1x10x10 | 500,000 | 2000 | 499 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/affine_1024d_10_80_200` | 10+80+200 | 1024 | UNet 1x32x32 | 500,000 | 500 | 286 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/affine_1024d_900` | 900 | 1024 | UNet 1x32x32 | 500,000 | 500 | 298 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/affine_3072d_10_80_200` | 10+80+200 | 3072 | UNet 3x32x32 | 500,000 | 500 | 401 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/affine_3072d_900` | 900 | 3072 | UNet 3x32x32 | 500,000 | 500 | 371 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/affine_3d_1_2_3` | 1+2+3 | 3 | MLP | 500,000 | 2000 | 301 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/affine_gaussian_100d_10_25_50` | 10+25+50 | 100 | UNet 1x10x10 | 500,000 | 2000 | 299 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/idr_affine_3d_1_2_3` | 1+2+3 | 784 | UNet 1x28x28 | 1,000,000 | 500 | 500 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/squiggly_100d_10_25_50` | 10+25+50 | 100 | UNet 1x10x10 | 500,000 | 2000 | 501 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/squiggly_1024d_10_80_200` | 10+80+200 | 1024 | UNet 1x32x32 | 50,000 | 500 | 399 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/squiggly_3072d_10_80_200` | 10+80+200 | 3072 | UNet 3x32x32 | 5,000 | 500 | 241 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `vpsde/squiggly_3072d_900` | 900 | 3072 | UNet 3x32x32 | 5,000 | 500 | 241 | 500 | 8 in [0.001, 0.2] | 6, 5 |
| `otcfm/affine_100d_10_30_90` | 10+30+90 | 100 | UNet 1x10x10 | 500,000 | 500 | 500 | 500 | 8 in [0.8, 0.999] | 6, 5 |
| `otcfm/affine_1024d_10_80_200` | 10+80+200 | 1024 | UNet 1x32x32 | 500,000 | 500 | 287 | 500 | 8 in [0.8, 0.999] | 6, 5 |
| `otcfm/affine_3072d_10_80_200` | 10+80+200 | 3072 | UNet 3x32x32 | 500,000 | 1000 | 401 | 500 | 8 in [0.8, 0.999] | 6, 5 |
| `otcfm/affine_gaussian_100d_10_25_50` | 10+25+50 | 100 | UNet 1x10x10 | 500,000 | 500 | 300 | 500 | 8 in [0.8, 0.999] | 6, 5 |
| `otcfm/squiggly_1024d_10_80_200` | 10+80+200 | 1024 | UNet 1x32x32 | 50,000 | 500 | 644 | 500 | 8 in [0.8, 0.999] | 6, 5 |
| `otcfm/squiggly_3072d_900` | 900 | 3072 | UNet 3x32x32 | 5,000 | 500 | 964 | 500 | 8 in [0.8, 0.999] | 6, 5 |

All configs use the learning rate `1e-4` with Adam, the transition-mass band
`eps = 0.2` in singular-value units, 81 thresholds, at least one singular value on each
side of the band, and the Hill exponent `p = 4`. The VP-SDE uses `beta_min = 0.1` and
`beta_max = 20`.

## Fields

- `data` gives the distribution (`affine`, `squiggly` or `idr`), its keyword arguments,
  the number of training points `size`, the sampling `seed`, and whether the coordinates
  are standardized.
- `network` gives the score or velocity network. `unet2d` networks read flat vectors
  through `UNet2DFlatAdapter` with the given `image_shape`.
- `training` gives the epochs, batch size, shuffling, learning rate and the number of
  checkpoints kept.
- `evaluation.times` is either `{start, stop, num}` for `numpy.linspace` or
  `{values: [...]}`. With `mirror: true` each time `t` is replaced by `1 - t`.
- `evaluation.exact` and `evaluation.slq` set the batch sizes and the Lanczos settings,
  and `evaluation.selection` the transition-mass rule.
