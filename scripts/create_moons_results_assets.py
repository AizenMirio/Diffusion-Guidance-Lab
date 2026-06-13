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


EXPS_DIR = ROOT / "exps"
PREFERRED_RUN_DIR = EXPS_DIR / "moons_report"
DDPM_RUN_NAME = "ddpm_2_100_0.0001_0.02_moons_linear"
CFG_RUN_NAME = "cfg_2_100_0.0001_0.02_moons_linear"
ASSET_DIR = ROOT / "reports" / "assets"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_tensor(path):
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path)


def resolve_run_dir(run_name):
    preferred = PREFERRED_RUN_DIR / run_name
    if preferred.exists():
        return preferred

    matches = [path for path in EXPS_DIR.rglob(run_name) if path.is_dir()]
    if not matches:
        raise FileNotFoundError(f"Could not locate run directory for {run_name}")

    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]


def plot_training_curves():
    ddpm_run = resolve_run_dir(DDPM_RUN_NAME)
    cfg_run = resolve_run_dir(CFG_RUN_NAME)
    ddpm_history = load_json(ddpm_run / "train_history.json")
    cfg_history = load_json(cfg_run / "train_history.json")

    plt.figure(figsize=(7, 4))
    plt.plot([r["epoch"] for r in ddpm_history], [r["loss"] for r in ddpm_history], label="Unconditional DDPM")
    plt.plot([r["epoch"] for r in cfg_history], [r["loss"] for r in cfg_history], label="Conditional CFG model")
    plt.xlabel("Epoch")
    plt.ylabel("Noise-prediction MSE")
    plt.title("Moons DDPM Training Curves")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(ASSET_DIR / "moons_training_curves.png", dpi=180)
    plt.close()


def scatter_panel(ax, points, title, color="#2563eb", background=None):
    if background is not None:
        ax.scatter(background[:, 0], background[:, 1], s=4, c="#d1d5db", alpha=0.35, linewidths=0)
    ax.scatter(points[:, 0], points[:, 1], s=7, c=color, alpha=0.65, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_guidance_sweep():
    ddpm_run = resolve_run_dir(DDPM_RUN_NAME)
    cfg_run = resolve_run_dir(CFG_RUN_NAME)
    X, y = dataset.load_dataset("moons")
    X = X.numpy()
    y = y.numpy()
    class0 = X[y == 0]
    class1 = X[y == 1]

    panels = [
        ("Real data", torch.tensor(X), "#111827", None),
        ("DDPM", load_tensor(ddpm_run / "samples_seed301.pth"), "#2563eb", X),
        ("CFG c0 g=0.0", load_tensor(cfg_run / "samples_seed302_class0_g0.0.pth"), "#059669", class0),
        ("CFG c0 g=0.5", load_tensor(cfg_run / "samples_seed302_class0_g0.5.pth"), "#059669", class0),
        ("CFG c0 g=1.0", load_tensor(cfg_run / "samples_seed302_class0_g1.0.pth"), "#059669", class0),
        ("CFG c0 g=2.0", load_tensor(cfg_run / "samples_seed302_class0_g2.0.pth"), "#059669", class0),
        ("CFG c0 g=5.0", load_tensor(cfg_run / "samples_seed302_class0_g5.0.pth"), "#b45309", class0),
        ("CFG c1 g=1.0", load_tensor(cfg_run / "samples_seed303_class1_g1.0.pth"), "#7c3aed", class1),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (title, points, color, background) in zip(axes.ravel(), panels):
        scatter_panel(ax, points.detach().cpu().numpy(), title, color=color, background=background)
    fig.suptitle("Moons DDPM and Classifier-Free Guidance Samples", fontsize=14)
    plt.tight_layout()
    plt.savefig(ASSET_DIR / "moons_guidance_sweep.png", dpi=180)
    plt.close()


def main():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_guidance_sweep()
    print(f"Wrote results assets to {ASSET_DIR}")


if __name__ == "__main__":
    main()
