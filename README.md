# Diffusion Guidance Lab

DDPM and classifier-free guidance experiments on toy 2D datasets, with
reproducible evaluation and visualizations.

It includes compact implementations and experiments for unconditional diffusion
sampling, class-conditional generation, and lightweight evaluation on toy 2D
datasets. Originally developed as IIT Bombay coursework and later cleaned for
reproducibility.

## What This Project Demonstrates

- **Unconditional DDPM sampling:** forward noising, reverse denoising, and
  sample generation on synthetic datasets.
- **Conditional diffusion models:** class-conditional DDPM training with label
  embeddings.
- **Classifier-free guidance:** conditional dropout and null-label guidance for
  controllable sampling.
- **Lightweight evaluation:** approximate NLL and Earth Mover's Distance for
  comparing generated samples with the target distribution.
- **Reproducible experiments:** checked-in reports, asset-generation scripts,
  and commands for rerunning the main experiments.

## Why It Matters

Diffusion models are useful for studying iterative generation, conditioning,
and sampling tradeoffs. Even in low-dimensional settings, they make it easy to
inspect how the noise schedule, model capacity, and guidance strength affect
sample quality and distribution coverage.

## Repository Map

| Path | Purpose |
| --- | --- |
| `ddpm.py` | Main training, sampling, classifier-free guidance, and evaluation entrypoint. |
| `ddpm_n.py` | Earlier unconditional diffusion script kept as reference coursework code. |
| `dataset.py` | Synthetic dataset generation and file-backed dataset loading. |
| `utils.py` | Plotting, seeding, NLL, and EMD helper functions. |
| `scripts/` | Experiment runners and report-asset generation scripts. |
| `reports/DDPM_MOONS_RESULTS.md` | Single-dataset summary for the `moons` experiments. |
| `reports/ALL_DATASETS_RESULTS.md` | Multi-dataset DDPM and classifier-free guidance sweep. |
| `reports/assets/` | Checked-in figures and aggregated metrics exported from completed runs. |

## Quick Start

Create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train and sample an unconditional DDPM:

```powershell
.\.venv\Scripts\python.exe ddpm.py --mode train_sample --dataset moons --n_dim 2 --n_steps 10 --epochs 1 --batch_size 512 --n_samples 32 --scheduler linear --seed 7
```

Train and sample a conditional DDPM with classifier-free guidance:

```powershell
.\.venv\Scripts\python.exe ddpm.py --mode train_sample --conditional --dataset moons --n_dim 2 --n_steps 10 --epochs 1 --batch_size 512 --n_samples 32 --scheduler linear --seed 11 --guidance_scale 1.0 --class_label 0
```

Run sampling with lightweight metrics:

```powershell
.\.venv\Scripts\python.exe ddpm.py --mode sample --dataset moons --n_dim 2 --n_steps 10 --n_samples 32 --scheduler linear --seed 7 --eval --emd_samples 32
```

Outputs are written under `exps/`, which is ignored by git.

## Reproducing The Checked-In Results

Run the multi-dataset experiment sweep:

```powershell
.\scripts\run_available_dataset_experiments.ps1
```

Regenerate the report assets:

```powershell
.\.venv\Scripts\python.exe scripts\create_moons_results_assets.py
.\.venv\Scripts\python.exe scripts\create_all_dataset_results_assets.py
```

## Reported Results

The checked-in reports cover the generated datasets `moons`, `circles`,
`manycircles`, and `blobs`.

- [reports/DDPM_MOONS_RESULTS.md](reports/DDPM_MOONS_RESULTS.md) summarizes the
  `moons` guidance sweep and training curves.
- [reports/ALL_DATASETS_RESULTS.md](reports/ALL_DATASETS_RESULTS.md) summarizes
  the cross-dataset behavior of unconditional DDPM sampling and classifier-free
  guidance.

![Moons guidance sweep](reports/assets/moons_guidance_sweep.png)

Across these runs, moderate guidance scales improve class-conditional alignment,
while larger guidance scales can reduce coverage.

## Limitations

- The checked-in experiments are limited to low-dimensional toy datasets.
- Evaluation is lightweight and not multi-seed by default.
- `helix` and `albatross` require local `.npy` files that are not included in
  the repository.
