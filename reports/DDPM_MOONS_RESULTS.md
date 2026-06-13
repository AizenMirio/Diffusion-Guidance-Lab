# DDPM Moons Results

This report summarizes a DDPM and classifier-free guidance run on the `moons`
dataset.

## Setup

- Dataset: `moons`
- Data dimension: `2`
- Diffusion steps: `100`
- Noise schedule: linear beta schedule from `0.0001` to `0.02`
- Training epochs: `200`
- Batch size: `512`
- Samples per run: `1024`
- Evaluation sample size for EMD: `256`
- Model width: `hidden_dim=256`
- Time embedding: `time_embed_dim=64`
- Conditional class embedding: `class_embed_dim=32`

## Visual Results

![Moons guidance sweep](assets/moons_guidance_sweep.png)

![Training curves](assets/moons_training_curves.png)

## Metrics

Lower is better for both NLL and EMD. For conditional samples, metrics are computed against the real subset for the requested class, not against the full dataset.

| Model / Sampling Mode | Target | Guidance | Final Train Loss | NLL | EMD |
|---|---:|---:|---:|---:|---:|
| Unconditional DDPM | Full data | N/A | 0.4848 | 0.9297 | 37.6861 |
| CFG conditional | Class 0 | 0.0 | 0.3566 | 0.9747 | 183.3389 |
| CFG conditional | Class 0 | 0.5 | 0.3566 | 0.6256 | 90.1813 |
| CFG conditional | Class 0 | 1.0 | 0.3566 | 0.5052 | 41.6065 |
| CFG conditional | Class 0 | 2.0 | 0.3566 | 0.4556 | 39.2592 |
| CFG conditional | Class 0 | 5.0 | 0.3566 | 0.5325 | 74.3097 |
| CFG conditional | Class 1 | 1.0 | 0.3566 | 0.4907 | 17.5728 |

## Interpretation

The unconditional DDPM learns the broad two-moons support, but samples remain
more diffuse than the real data. This is consistent with a compact MLP trained
on a lightweight toy setup.

The classifier-free guidance sweep shows the expected control behavior:

- `g=0.0` behaves close to unconditional conditional-model sampling and is broad.
- `g=0.5` starts pulling samples toward the requested class.
- `g=1.0` and `g=2.0` are the best tradeoff range in this run.
- `g=5.0` over-guides: visually sharper, but less faithful by EMD.

These runs show the usual guidance tradeoff: improved class alignment at
moderate scales, followed by reduced coverage when the guidance scale becomes
too large.

## Reproduction Commands

Unconditional DDPM:

```powershell
.\.venv\Scripts\python.exe ddpm.py --mode train_sample --dataset moons --n_dim 2 --n_steps 100 --epochs 200 --batch_size 512 --n_samples 1024 --scheduler linear --seed 301 --hidden_dim 256 --time_embed_dim 64 --out_dir exps\moons_report --eval --emd_samples 256
```

Conditional CFG:

```powershell
.\.venv\Scripts\python.exe ddpm.py --mode train_sample --conditional --dataset moons --n_dim 2 --n_steps 100 --epochs 200 --batch_size 512 --n_samples 1024 --scheduler linear --seed 302 --hidden_dim 256 --time_embed_dim 64 --class_embed_dim 32 --out_dir exps\moons_report --guidance_scale 1.0 --class_label 0 --eval --emd_samples 256
```

Guidance sweep:

```powershell
$scales = @(0, 0.5, 1, 2, 5)
foreach ($scale in $scales) {
  .\.venv\Scripts\python.exe ddpm.py --mode sample --conditional --dataset moons --n_dim 2 --n_steps 100 --n_samples 1024 --scheduler linear --seed 302 --hidden_dim 256 --time_embed_dim 64 --class_embed_dim 32 --out_dir exps\moons_report --guidance_scale $scale --class_label 0 --eval --emd_samples 256
}
```

Regenerate report assets:

```powershell
.\.venv\Scripts\python.exe scripts\create_moons_results_assets.py
```

## Further Experiments

One extension is to replace class conditioning with action conditioning:

```text
class label -> action / state-history embedding
```

This would change the task from static class-conditional sampling to predicting
future states under chosen actions in a simple toy setting.
