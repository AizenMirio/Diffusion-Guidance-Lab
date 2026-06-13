import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import dataset


RUN_ROOT = ROOT / "exps" / "all_datasets"
ASSET_DIR = ROOT / "reports" / "assets" / "all_datasets"

DATASETS = {
    "moons": {"seed": 401, "classes": [0, 1]},
    "circles": {"seed": 501, "classes": [0, 1]},
    "manycircles": {"seed": 601, "classes": [0, 4]},
    "blobs": {"seed": 701, "classes": [0, 1]},
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_tensor(path):
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path)


def run_dir(prefix, name):
    return RUN_ROOT / f"{prefix}_2_100_0.0001_0.02_{name}_linear"


def final_loss(path):
    history = load_json(path / "train_history.json")
    return history[-1]["loss"]


def metric(path):
    data = load_json(path)
    return data["nll"], data["emd"]


def scatter_panel(ax, points, title, color, background=None):
    if background is not None:
        ax.scatter(background[:, 0], background[:, 1], s=4, c="#d1d5db", alpha=0.35, linewidths=0)
    ax.scatter(points[:, 0], points[:, 1], s=7, c=color, alpha=0.65, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_dataset(name, cfg):
    X, y = dataset.load_dataset(name)
    X_np = X.numpy()
    y_np = y.numpy()
    c0, c_other = cfg["classes"]
    seed = cfg["seed"]

    ddpm_dir = run_dir("ddpm", name)
    cfg_dir = run_dir("cfg", name)

    panels = [
        ("Real data", torch.tensor(X_np), "#111827", None),
        ("DDPM full", load_tensor(ddpm_dir / f"samples_seed{seed}.pth"), "#2563eb", X_np),
        ("CFG c0 g=0.0", load_tensor(cfg_dir / f"samples_seed{seed + 1}_class{c0}_g0.0.pth"), "#059669", X_np[y_np == c0]),
        ("CFG c0 g=0.5", load_tensor(cfg_dir / f"samples_seed{seed + 1}_class{c0}_g0.5.pth"), "#059669", X_np[y_np == c0]),
        ("CFG c0 g=1.0", load_tensor(cfg_dir / f"samples_seed{seed + 1}_class{c0}_g1.0.pth"), "#059669", X_np[y_np == c0]),
        ("CFG c0 g=2.0", load_tensor(cfg_dir / f"samples_seed{seed + 1}_class{c0}_g2.0.pth"), "#059669", X_np[y_np == c0]),
        ("CFG c0 g=5.0", load_tensor(cfg_dir / f"samples_seed{seed + 1}_class{c0}_g5.0.pth"), "#b45309", X_np[y_np == c0]),
        (f"CFG c{c_other} g=1.0", load_tensor(cfg_dir / f"samples_seed{seed + 2}_class{c_other}_g1.0.pth"), "#7c3aed", X_np[y_np == c_other]),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (title, points, color, background) in zip(axes.ravel(), panels):
        scatter_panel(ax, points.detach().cpu().numpy(), title, color, background)
    fig.suptitle(f"{name}: DDPM and Classifier-Free Guidance", fontsize=14)
    plt.tight_layout()
    output_path = ASSET_DIR / f"{name}_guidance_grid.png"
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path


def collect_summary():
    rows = []
    for name, cfg in DATASETS.items():
        seed = cfg["seed"]
        c0, c_other = cfg["classes"]
        ddpm_dir = run_dir("ddpm", name)
        cfg_dir = run_dir("cfg", name)

        nll, emd = metric(ddpm_dir / f"eval_seed{seed}.json")
        rows.append({
            "dataset": name,
            "model": "DDPM",
            "target": "full",
            "guidance": "N/A",
            "final_loss": final_loss(ddpm_dir),
            "nll": nll,
            "emd": emd,
        })

        cfg_loss = final_loss(cfg_dir)
        for scale in [0, 0.5, 1, 2, 5]:
            nll, emd = metric(cfg_dir / f"eval_seed{seed + 1}_class{c0}_g{float(scale)}.json")
            rows.append({
                "dataset": name,
                "model": "CFG",
                "target": f"class {c0}",
                "guidance": scale,
                "final_loss": cfg_loss,
                "nll": nll,
                "emd": emd,
            })

        nll, emd = metric(cfg_dir / f"eval_seed{seed + 2}_class{c_other}_g1.0.json")
        rows.append({
            "dataset": name,
            "model": "CFG",
            "target": f"class {c_other}",
            "guidance": 1,
            "final_loss": cfg_loss,
            "nll": nll,
            "emd": emd,
        })

    return rows


def write_summary(rows):
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ASSET_DIR / "all_dataset_metrics.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return output_path


def main():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [plot_dataset(name, cfg) for name, cfg in DATASETS.items()]
    rows = collect_summary()
    summary_path = write_summary(rows)
    print(f"Wrote {summary_path}")
    for output in outputs:
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
