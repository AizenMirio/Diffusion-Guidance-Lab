import torch
import torch.utils.data
from tqdm.auto import tqdm
from torch import nn
import argparse
import torch.nn.functional as F
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

import utils
import dataset


class NoiseScheduler():
    """
    Noise scheduler for DDPM with support for linear and cosine schedules.
    """
    def __init__(self, num_timesteps=50, type="linear", beta_start=0.0001, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.type = type

        if type == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif type == "cosine":
            self.betas = torch.tensor(self.cosine_schedule(num_timesteps), dtype=torch.float32)
        else:
            raise NotImplementedError("Only linear and cosine schedules are supported")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def cosine_schedule(self, timesteps):
        s = 0.008
        steps = np.linspace(0, timesteps, timesteps + 1)
        f = np.cos((steps / timesteps + s) / (1 + s) * (np.pi / 2)) ** 2
        alphas_cumprod = f / f[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, 0.0001, 0.02)

    def __len__(self):
        return self.num_timesteps

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self


class DDPM(nn.Module):
    """
    Unconditional DDPM model for noise prediction.
    """
    def __init__(self, n_dim=3, n_steps=200):
        super().__init__()
        self.n_steps = n_steps
        self.n_dim = n_dim

        # Time embedding (simple MLP)
        self.time_embed = nn.Linear(1, 16)

        # Noise prediction model (MLP)
        self.model = nn.Sequential(
            nn.Linear(n_dim + 16, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)
        )

    def forward(self, x, t):
        t_embed = self.time_embed(t.view(-1, 1).float())
        x = torch.cat([x, t_embed], dim=1)
        return self.model(x)


def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    """
    Train the DDPM model.
    """
    model.train()
    loss_fn = nn.MSELoss()
    model_device = next(model.parameters()).device
    noise_scheduler.to(model_device)

    for epoch in range(epochs):
        for x, _ in tqdm(dataloader):
            x = x.to(model_device)
            t = torch.randint(0, noise_scheduler.num_timesteps, (x.shape[0],), device=model_device)

            # Add noise
            noise = torch.randn_like(x)
            alpha_cumprod_t = noise_scheduler.alphas_cumprod[t].view(-1, 1)
            x_t = torch.sqrt(alpha_cumprod_t) * x + torch.sqrt(1 - alpha_cumprod_t) * noise

            # Predict noise
            noise_pred = model(x_t, t.float())

            # Compute loss
            loss = loss_fn(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

    torch.save(model.state_dict(), f"{run_name}/model.pth")


@torch.no_grad()
def sample(model, n_samples, noise_scheduler):
    """
    Sample from the trained DDPM model.
    """
    model.eval()
    model_device = next(model.parameters()).device
    noise_scheduler.to(model_device)
    x = torch.randn(n_samples, model.n_dim, device=model_device)

    for t in reversed(range(noise_scheduler.num_timesteps)):
        z = torch.randn_like(x) if t > 0 else 0
        alpha_cumprod_t = noise_scheduler.alphas_cumprod[t].view(-1, 1)
        beta_t = noise_scheduler.betas[t].view(-1, 1)
        alpha_t = noise_scheduler.alphas[t].view(-1, 1)

        pred_noise = model(x, torch.full((n_samples,), t, device=model_device, dtype=torch.float32))
        x = (x - beta_t * pred_noise / torch.sqrt(1 - alpha_cumprod_t)) / torch.sqrt(alpha_t) + torch.sqrt(beta_t) * z

    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--n_steps", type=int, default=100)
    parser.add_argument("--lbeta", type=float, default=0.0001)
    parser.add_argument("--ubeta", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n_samples", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--scheduler", choices=['linear', 'cosine'], default='linear')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_dim", type=int, default=2)
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args()
    utils.seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_name = f'exps/legacy_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}_{args.scheduler}'
    os.makedirs(run_name, exist_ok=True)

    model = DDPM(n_dim=args.n_dim, n_steps=args.n_steps).to(device)
    noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, type=args.scheduler, beta_start=args.lbeta, beta_end=args.ubeta)

    if args.mode == 'train':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        data_X, data_y = dataset.load_dataset(args.dataset)
        data_X = data_X.to(device)
        data_y = data_y.to(device)
        dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data_X, data_y), batch_size=args.batch_size, shuffle=True)
        train(model, noise_scheduler, dataloader, optimizer, args.epochs, run_name)

    elif args.mode == 'sample':
        model.load_state_dict(torch.load(f'{run_name}/model.pth', map_location=device))
        samples = sample(model, args.n_samples, noise_scheduler)
        torch.save(samples, f'{run_name}/samples_{args.seed}_{args.n_samples}.pth')

        # Visualize samples (for 2D data)
        if args.n_dim == 2:
            samples = samples.cpu().numpy()
            plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5)
            plt.savefig(f'{run_name}/samples_plot.png')
            if args.show:
                plt.show(block=False)
            plt.close()

    else:
        raise ValueError(f"Invalid mode {args.mode}")
