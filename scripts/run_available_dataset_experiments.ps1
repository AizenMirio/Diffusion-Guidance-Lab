$ErrorActionPreference = "Stop"

$python = ".\.venv\Scripts\python.exe"
$common = @(
  "--n_dim", "2",
  "--n_steps", "100",
  "--epochs", "200",
  "--batch_size", "512",
  "--n_samples", "1024",
  "--scheduler", "linear",
  "--hidden_dim", "256",
  "--time_embed_dim", "64",
  "--out_dir", "exps\all_datasets",
  "--eval",
  "--emd_samples", "256"
)

$datasets = @(
  @{ Name = "moons"; Classes = @(0, 1); Seed = 401 },
  @{ Name = "circles"; Classes = @(0, 1); Seed = 501 },
  @{ Name = "manycircles"; Classes = @(0, 4); Seed = 601 },
  @{ Name = "blobs"; Classes = @(0, 1); Seed = 701 }
)

$guidanceScales = @(0, 0.5, 1, 2, 5)

foreach ($dataset in $datasets) {
  $name = $dataset.Name
  $seed = $dataset.Seed

  Write-Host "=== Unconditional DDPM: $name ==="
  & $python ddpm.py --mode train_sample --dataset $name --seed $seed @common

  Write-Host "=== Conditional CFG train: $name ==="
  & $python ddpm.py --mode train_sample --conditional --dataset $name --seed ($seed + 1) @common --class_embed_dim 32 --guidance_scale 1.0 --class_label $dataset.Classes[0]

  foreach ($scale in $guidanceScales) {
    Write-Host "=== CFG sample: $name class=$($dataset.Classes[0]) guidance=$scale ==="
    & $python ddpm.py --mode sample --conditional --dataset $name --seed ($seed + 1) @common --class_embed_dim 32 --guidance_scale $scale --class_label $dataset.Classes[0]
  }

  if ($dataset.Classes.Count -gt 1) {
    $otherClass = $dataset.Classes[1]
    Write-Host "=== CFG sample: $name class=$otherClass guidance=1.0 ==="
    & $python ddpm.py --mode sample --conditional --dataset $name --seed ($seed + 2) @common --class_embed_dim 32 --guidance_scale 1.0 --class_label $otherClass
  }
}
