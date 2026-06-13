import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.utils.data
from torch import nn
from tqdm.auto import tqdm

import dataset
import utils


class NoiseScheduler:
    """
    Noise scheduler for DDPM training and sampling.

    The scheduler owns the beta/alpha constants for the forward noising process:
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon.
    """

    def __init__(
        self,
        num_timesteps=50,
        type="linear",
        beta_start=0.0001,
        beta_end=0.02,
        **kwargs,
    ):
        self.num_timesteps = num_timesteps
        self.type = type

        if type == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif type == "cosine":
            self.betas = torch.tensor(self._cosine_schedule(num_timesteps), dtype=torch.float32)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    @staticmethod
    def _cosine_schedule(timesteps):
        s = 0.008
        steps = np.linspace(0, timesteps, timesteps + 1)
        f = np.cos((steps / timesteps + s) / (1 + s) * (np.pi / 2)) ** 2
        alphas_cumprod = f / f[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, 0.0001, 0.02)

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self

    def add_noise(self, x, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x)
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        return sqrt_alpha_bar * x + sqrt_one_minus_alpha_bar * noise, noise

    def __len__(self):
        return self.num_timesteps


class DDPM(nn.Module):
    def __init__(self, n_dim=3, n_steps=200, hidden_dim=128, time_embed_dim=32):
        """
        Unconditional noise-prediction network.
        """
        super().__init__()
        self.n_dim = n_dim
        self.n_steps = n_steps

        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.model = nn.Sequential(
            nn.Linear(n_dim + time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_dim),
        )

    def _embed_time(self, t):
        t = t.float().view(-1, 1) / max(self.n_steps - 1, 1)
        return self.time_embed(t)

    def forward(self, x, t):
        t_embed = self._embed_time(t)
        return self.model(torch.cat([x, t_embed], dim=1))


class ConditionalDDPM(nn.Module):
    def __init__(
        self,
        n_classes=2,
        n_dim=3,
        n_steps=200,
        hidden_dim=128,
        time_embed_dim=32,
        class_embed_dim=16,
    ):
        """
        Class-conditional noise-prediction network.

        The extra class index `n_classes` is reserved as the null label for
        classifier-free guidance training.
        """
        super().__init__()
        self.n_classes = n_classes
        self.null_class = n_classes
        self.n_dim = n_dim
        self.n_steps = n_steps

        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.class_embed = nn.Embedding(n_classes + 1, class_embed_dim)
        self.model = nn.Sequential(
            nn.Linear(n_dim + time_embed_dim + class_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_dim),
        )

    def _embed_time(self, t):
        t = t.float().view(-1, 1) / max(self.n_steps - 1, 1)
        return self.time_embed(t)

    def forward(self, x, t, y):
        y = y.long().view(-1)
        t_embed = self._embed_time(t)
        y_embed = self.class_embed(y)
        return self.model(torch.cat([x, t_embed, y_embed], dim=1))


class ClassifierDDPM:
    """
    Lightweight diffusion-based classifier.

    For each candidate label, it asks which label lets the conditional DDPM
    predict injected noise most accurately. It is intended as a diagnostic
    helper rather than a general-purpose classifier.
    """

    def __init__(self, model: ConditionalDDPM, noise_scheduler: NoiseScheduler, n_trials=8):
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.n_trials = n_trials

    def __call__(self, x):
        return self.predict(x)

    @torch.no_grad()
    def predict(self, x):
        return torch.argmax(self.predict_proba(x), dim=1)

    @torch.no_grad()
    def predict_proba(self, x):
        self.model.eval()
        device = next(self.model.parameters()).device
        self.noise_scheduler.to(device)
        x = x.to(device)
        scores = []

        for class_id in range(self.model.n_classes):
            class_scores = []
            for _ in range(self.n_trials):
                t = torch.randint(0, self.noise_scheduler.num_timesteps, (x.shape[0],), device=device)
                noise = torch.randn_like(x)
                x_t, true_noise = self.noise_scheduler.add_noise(x, t, noise)
                labels = torch.full((x.shape[0],), class_id, device=device, dtype=torch.long)
                pred_noise = self.model(x_t, t, labels)
                mse = torch.mean((pred_noise - true_noise) ** 2, dim=1)
                class_scores.append(-mse)
            scores.append(torch.stack(class_scores, dim=0).mean(dim=0))

        return torch.softmax(torch.stack(scores, dim=1), dim=1)


def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name, condition_dropout=0.1):
    """
    Train an unconditional or conditional DDPM model.
    """
    run_path = Path(run_name)
    run_path.mkdir(parents=True, exist_ok=True)

    model.train()
    loss_fn = nn.MSELoss()
    device = next(model.parameters()).device
    noise_scheduler.to(device)
    history = []

    for epoch in range(epochs):
        running_loss = 0.0
        n_batches = 0

        for x, y in tqdm(dataloader, desc=f"epoch {epoch + 1}/{epochs}", leave=False):
            x = x.to(device)
            t = torch.randint(0, noise_scheduler.num_timesteps, (x.shape[0],), device=device)
            x_t, noise = noise_scheduler.add_noise(x, t)

            if isinstance(model, ConditionalDDPM):
                y = y.to(device).long()
                if condition_dropout > 0:
                    dropout_mask = torch.rand(y.shape, device=device) < condition_dropout
                    y = torch.where(dropout_mask, torch.full_like(y, model.null_class), y)
                noise_pred = model(x_t, t, y)
            else:
                noise_pred = model(x_t, t)

            loss = loss_fn(noise_pred, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        mean_loss = running_loss / max(n_batches, 1)
        history.append({"epoch": epoch + 1, "loss": mean_loss})
        print(f"Epoch {epoch + 1}/{epochs} - loss: {mean_loss:.6f}")

    torch.save(model.state_dict(), run_path / "model.pth")
    with open(run_path / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history


@torch.no_grad()
def sample(model, n_samples, noise_scheduler, return_intermediate=False):
    """
    Sample from an unconditional DDPM model.
    """
    if isinstance(model, ConditionalDDPM):
        raise TypeError("Use sampleCFG for ConditionalDDPM models.")

    model.eval()
    device = next(model.parameters()).device
    noise_scheduler.to(device)
    x = torch.randn(n_samples, model.n_dim, device=device)
    intermediates = []

    for t in reversed(range(noise_scheduler.num_timesteps)):
        z = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        alpha_bar_t = noise_scheduler.alphas_cumprod[t].view(1, 1)
        beta_t = noise_scheduler.betas[t].view(1, 1)
        alpha_t = noise_scheduler.alphas[t].view(1, 1)
        t_tensor = torch.full((n_samples,), t, device=device, dtype=torch.long)

        pred_noise = model(x, t_tensor)
        x = (x - beta_t * pred_noise / torch.sqrt(1 - alpha_bar_t)) / torch.sqrt(alpha_t)
        x = x + torch.sqrt(beta_t) * z

        if return_intermediate:
            intermediates.append(x.detach().cpu())

    return intermediates if return_intermediate else x


@torch.no_grad()
def sampleCFG(model, n_samples, noise_scheduler, guidance_scale, class_label, return_intermediate=False):
    """
    Sample from a conditional model using classifier-free guidance.

    epsilon_guided = epsilon_uncond + guidance_scale * (epsilon_cond - epsilon_uncond)
    """
    if not isinstance(model, ConditionalDDPM):
        raise TypeError("sampleCFG expects a ConditionalDDPM model.")

    model.eval()
    device = next(model.parameters()).device
    noise_scheduler.to(device)
    x = torch.randn(n_samples, model.n_dim, device=device)
    class_labels = torch.full((n_samples,), class_label, device=device, dtype=torch.long)
    null_labels = torch.full((n_samples,), model.null_class, device=device, dtype=torch.long)
    intermediates = []

    for t in reversed(range(noise_scheduler.num_timesteps)):
        z = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        alpha_bar_t = noise_scheduler.alphas_cumprod[t].view(1, 1)
        beta_t = noise_scheduler.betas[t].view(1, 1)
        alpha_t = noise_scheduler.alphas[t].view(1, 1)
        t_tensor = torch.full((n_samples,), t, device=device, dtype=torch.long)

        pred_uncond = model(x, t_tensor, null_labels)
        pred_cond = model(x, t_tensor, class_labels)
        pred_noise = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

        x = (x - beta_t * pred_noise / torch.sqrt(1 - alpha_bar_t)) / torch.sqrt(alpha_t)
        x = x + torch.sqrt(beta_t) * z

        if return_intermediate:
            intermediates.append(x.detach().cpu())

    return intermediates if return_intermediate else x


def sampleSVDD(model, n_samples, noise_scheduler, reward_scale, reward_fn):
    """
    Placeholder for reward-guided sampling.

    Kept to preserve the original coursework API.
    """
    raise NotImplementedError("SVDD sampling is not implemented in this repository.")


def get_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(requested)


def infer_n_classes(y):
    if y is None:
        raise ValueError("Conditional training requires labels, but this dataset returned y=None.")
    return int(y.max().item()) + 1


def build_run_name(args):
    model_tag = "cfg" if args.conditional else "ddpm"
    return Path(args.out_dir) / (
        f"{model_tag}_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_"
        f"{args.dataset}_{args.scheduler}"
    )


def load_state_dict(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def save_samples_plot(samples, output_path, title=None, show=False):
    samples_np = samples.detach().cpu().numpy()
    plt.figure(figsize=(6, 6))
    plt.scatter(samples_np[:, 0], samples_np[:, 1], s=8, alpha=0.55)
    plt.xlim(-1.3, 1.3)
    plt.ylim(-1.3, 1.3)
    plt.gca().set_aspect("equal", adjustable="box")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    if show:
        plt.show(block=False)
    plt.close()


def maybe_evaluate(
    samples,
    data_X,
    run_path,
    emd_samples,
    metrics_name="eval_metrics.json",
    data_y=None,
    class_label=None,
):
    samples_cpu = samples.detach().cpu()
    data_cpu = data_X.detach().cpu()
    if data_y is not None and class_label is not None:
        label_mask = data_y.detach().cpu() == class_label
        data_cpu = data_cpu[label_mask]

    eval_data = {}

    eval_size = min(emd_samples, len(samples_cpu), len(data_cpu))
    sample_subset = utils.sample(samples_cpu, size=eval_size)
    data_subset = utils.sample(data_cpu, size=eval_size)

    eval_data["nll"] = float(utils.get_nll(data_cpu, samples_cpu).item())
    eval_data["emd"] = float(utils.get_emd(data_subset.numpy(), sample_subset.numpy()))
    eval_data["eval_samples"] = eval_size
    if class_label is not None:
        eval_data["class_label"] = int(class_label)

    with open(run_path / metrics_name, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    print(f"Eval - NLL: {eval_data['nll']:.4f}, EMD: {eval_data['emd']:.4f}")
    return eval_data


def main():
    parser = argparse.ArgumentParser(description="Train and sample toy DDPM/CFG models.")
    parser.add_argument("--mode", choices=["train", "sample", "train_sample"], default="sample")
    parser.add_argument("--conditional", action="store_true", help="Use ConditionalDDPM with CFG support.")
    parser.add_argument("--n_steps", type=int, default=100)
    parser.add_argument("--lbeta", type=float, default=0.0001)
    parser.add_argument("--ubeta", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n_samples", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dataset", type=str, default="moons")
    parser.add_argument("--scheduler", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_dim", type=int, default=2)
    parser.add_argument("--n_classes", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--time_embed_dim", type=int, default=32)
    parser.add_argument("--class_embed_dim", type=int, default=16)
    parser.add_argument("--condition_dropout", type=float, default=0.1)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--class_label", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out_dir", type=str, default="exps")
    parser.add_argument("--show", action="store_true", help="Also display saved plots.")
    parser.add_argument("--eval", action="store_true", help="Compute lightweight NLL/EMD after sampling.")
    parser.add_argument("--emd_samples", type=int, default=256)

    args = parser.parse_args()
    utils.seed_everything(args.seed)
    device = get_device(args.device)

    run_path = build_run_name(args)
    run_path.mkdir(parents=True, exist_ok=True)

    data_X, data_y = dataset.load_dataset(args.dataset)
    if data_X.shape[1] != args.n_dim:
        raise ValueError(f"Dataset has dimension {data_X.shape[1]}, but --n_dim={args.n_dim}.")

    if args.conditional:
        n_classes = args.n_classes if args.n_classes is not None else infer_n_classes(data_y)
        model = ConditionalDDPM(
            n_classes=n_classes,
            n_dim=args.n_dim,
            n_steps=args.n_steps,
            hidden_dim=args.hidden_dim,
            time_embed_dim=args.time_embed_dim,
            class_embed_dim=args.class_embed_dim,
        ).to(device)
    else:
        model = DDPM(
            n_dim=args.n_dim,
            n_steps=args.n_steps,
            hidden_dim=args.hidden_dim,
            time_embed_dim=args.time_embed_dim,
        ).to(device)

    noise_scheduler = NoiseScheduler(
        num_timesteps=args.n_steps,
        type=args.scheduler,
        beta_start=args.lbeta,
        beta_end=args.ubeta,
    )

    config = vars(args).copy()
    config["device_resolved"] = str(device)
    config_name = "train_config.json" if args.mode in {"train", "train_sample"} else "sample_config.json"
    with open(run_path / config_name, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    if args.mode in {"train", "train_sample"}:
        if data_y is None:
            data_y = torch.zeros(len(data_X), dtype=torch.long)
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(data_X, data_y),
            batch_size=args.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        train(
            model,
            noise_scheduler,
            dataloader,
            optimizer,
            args.epochs,
            run_path,
            condition_dropout=args.condition_dropout,
        )

    if args.mode in {"sample", "train_sample"}:
        model.load_state_dict(load_state_dict(run_path / "model.pth", device))

        if args.conditional:
            samples = sampleCFG(
                model,
                args.n_samples,
                noise_scheduler,
                guidance_scale=args.guidance_scale,
                class_label=args.class_label,
            )
            sample_name = f"samples_seed{args.seed}_class{args.class_label}_g{args.guidance_scale}.pth"
            plot_name = f"samples_seed{args.seed}_class{args.class_label}_g{args.guidance_scale}.png"
            title = f"{args.dataset} class={args.class_label}, guidance={args.guidance_scale}"
        else:
            samples = sample(model, args.n_samples, noise_scheduler)
            sample_name = f"samples_seed{args.seed}.pth"
            plot_name = f"samples_seed{args.seed}.png"
            title = f"{args.dataset} DDPM samples"

        torch.save(samples.detach().cpu(), run_path / sample_name)
        if args.n_dim == 2:
            save_samples_plot(samples, run_path / plot_name, title=title, show=args.show)
        if args.eval:
            if args.conditional:
                metrics_name = f"eval_seed{args.seed}_class{args.class_label}_g{args.guidance_scale}.json"
            else:
                metrics_name = f"eval_seed{args.seed}.json"
            maybe_evaluate(
                samples,
                data_X,
                run_path,
                args.emd_samples,
                metrics_name=metrics_name,
                data_y=data_y if args.conditional else None,
                class_label=args.class_label if args.conditional else None,
            )


if __name__ == "__main__":
    main()
