# All-Dataset DDPM / CFG Sweep

This report summarizes an experiment sweep across every dataset currently
available without external files: `moons`, `circles`, `manycircles`, and
`blobs`. The missing file-backed datasets, `helix` and `albatross`, were not
run because `data/helix.npy` and `data/albatross.npy` are not present in the
repository.

## Experiment Setup

- Models: unconditional DDPM and conditional DDPM with classifier-free guidance.
- Denoising steps: 100.
- Training: 200 epochs, batch size 512.
- Samples per run: 1024.
- Evaluation subset for EMD: 256 samples.
- Scheduler: linear beta schedule.
- Output directory: `exps/all_datasets`.
- Aggregated metrics: `reports/assets/all_datasets/all_dataset_metrics.json`.

The evaluation uses an approximate KDE negative log-likelihood and Earth
Mover's Distance on sampled points. Negative NLL values can appear for
continuous density estimates and should be interpreted comparatively, not as
classification-style losses.

## Visual Summary

### Moons

![Moons guidance grid](assets/all_datasets/moons_guidance_grid.png)

Classifier-free guidance works clearly on `moons`. Guidance `1.0` gives the
best EMD for class 0, while stronger guidance lowers the approximate NLL but
starts hurting distribution coverage. This illustrates the usual
quality-diversity trade-off.

### Circles

![Circles guidance grid](assets/all_datasets/circles_guidance_grid.png)

The unconditional model learns the full ring structure, and conditional
sampling separates the target ring well. Guidance `1.0` is again the best
measured setting for class 0. Very high guidance produces sharper-looking
samples but worsens EMD, which suggests over-concentration.

### Many Circles

![Manycircles guidance grid](assets/all_datasets/manycircles_guidance_grid.png)

Labels correspond to local clusters, so CFG has a more localized target than in
the broader two-class datasets. For class 0, guidance `1.0` gives the lowest
EMD in this sweep.

### Blobs

![Blobs guidance grid](assets/all_datasets/blobs_guidance_grid.png)

The unconditional model captures the global mixture well. Conditional class 0
is strong at guidance `1.0` and `2.0`; class 1 is visibly harder and retains
some bridge/noise between modes. This makes `blobs` a clear case for examining
where a small MLP diffusion model still struggles on asymmetric multimodal
targets.

## Metrics

Lower EMD is better. Lower NLL is generally better, but use it as a rough
relative diagnostic because it comes from a KDE estimate.

| Dataset | Model | Target | Guidance | Final Loss | NLL | EMD |
|---|---|---:|---:|---:|---:|---:|
| moons | DDPM | full | N/A | 0.494 | 0.930 | 38.31 |
| moons | CFG | class 0 | 0.0 | 0.373 | 1.038 | 163.71 |
| moons | CFG | class 0 | 0.5 | 0.373 | 0.648 | 61.34 |
| moons | CFG | class 0 | 1.0 | 0.373 | 0.504 | 17.85 |
| moons | CFG | class 0 | 2.0 | 0.373 | 0.416 | 40.60 |
| moons | CFG | class 0 | 5.0 | 0.373 | 0.409 | 52.37 |
| moons | CFG | class 1 | 1.0 | 0.373 | 0.488 | 19.29 |
| circles | DDPM | full | N/A | 0.496 | 0.988 | 35.37 |
| circles | CFG | class 0 | 0.0 | 0.441 | 1.100 | 38.88 |
| circles | CFG | class 0 | 0.5 | 0.441 | 1.104 | 28.18 |
| circles | CFG | class 0 | 1.0 | 0.441 | 1.118 | 26.10 |
| circles | CFG | class 0 | 2.0 | 0.441 | 1.139 | 28.66 |
| circles | CFG | class 0 | 5.0 | 0.441 | 1.161 | 47.08 |
| circles | CFG | class 1 | 1.0 | 0.441 | 0.711 | 29.12 |
| manycircles | DDPM | full | N/A | 0.429 | 0.566 | 38.15 |
| manycircles | CFG | class 0 | 0.0 | 0.221 | 0.610 | 154.45 |
| manycircles | CFG | class 0 | 0.5 | 0.221 | -0.135 | 42.83 |
| manycircles | CFG | class 0 | 1.0 | 0.221 | -0.291 | 9.03 |
| manycircles | CFG | class 0 | 2.0 | 0.221 | -0.334 | 24.58 |
| manycircles | CFG | class 0 | 5.0 | 0.221 | -0.360 | 33.64 |
| manycircles | CFG | class 4 | 1.0 | 0.221 | -0.282 | 14.39 |
| blobs | DDPM | full | N/A | 0.271 | 0.033 | 17.00 |
| blobs | CFG | class 0 | 0.0 | 0.209 | -0.084 | 59.62 |
| blobs | CFG | class 0 | 0.5 | 0.209 | -0.265 | 16.43 |
| blobs | CFG | class 0 | 1.0 | 0.209 | -0.294 | 10.50 |
| blobs | CFG | class 0 | 2.0 | 0.209 | -0.304 | 11.75 |
| blobs | CFG | class 0 | 5.0 | 0.209 | -0.294 | 32.69 |
| blobs | CFG | class 1 | 1.0 | 0.209 | 0.150 | 51.40 |

## Observations

Across the generated datasets, the same pattern appears repeatedly:

1. Unconditional DDPM samples capture the overall support of the data but remain
   more diffuse than the target distribution.
2. Classifier-free guidance improves class-conditional alignment at moderate
   guidance scales.
3. Very large guidance scales can reduce coverage even when individual samples
   look sharper.

Within this sweep, the lowest EMD appears on `manycircles` for class 0 at
guidance `1.0` with EMD `9.03`. The `moons` dataset provides the clearest
visual example of conditional control, while `blobs` shows the most obvious
failure mode for asymmetric multimodal targets.

## Further Experiments

Straightforward follow-up experiments include:

1. Run three seeds per dataset and report mean/std EMD.
2. Add a short ablation for guidance scale and conditional dropout.
3. Add an action-conditioned toy environment, where the conditioning input is an
   action or short state history instead of a class label.
4. Compare simple architecture or noise-schedule variants under the same
   evaluation setup.
