# cvae_beta_comparison.py
import os
import math
import random
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# -------------------------
# Config
# -------------------------
SEED = 42
BATCH_SIZE = 128
LR = 3e-4
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1e-4
EPOCHS = 16
WARMUP_EPOCHS = 8
LATENT_DIM = 2
LABEL_EMB_DIM = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRINT_EVERY = 1
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# For reproducibility
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# -------------------------
# Utils: initialization
# -------------------------
def init_weights_small(m):
    # small std init (1e-2) for conv/linear per spec
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, mean=0.0, std=1e-2)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# We'll zero-init final decoder conv weight and bias for stable start (per spec)
def zero_init(m):
    if isinstance(m, nn.Conv2d):
        nn.init.zeros_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
# -------------------------
# Model
# -------------------------
class CVAE(nn.Module):
    def __init__(self, latent_dim: int = 2, label_emb_dim: int = 16):
        super().__init__()
        self.label_emb = nn.Embedding(10, label_emb_dim)

        # Encoder convs
        # Conv(1→32, k=4, s=2, p=1) -> ReLU (28→14)
        # Conv(32→64, k=4, s=2, p=1) -> ReLU (14→7)
        # Conv(64→128, k=3, s=1, p=1) -> ReLU (7→7)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # 28->14
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 14->7
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # 7->7
            nn.ReLU(inplace=True),
        )
        enc_flatten_size = 128 * 7 * 7
        self.enc_fc = nn.Sequential(
            nn.Linear(enc_flatten_size + label_emb_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)  # outputs log σ^2

        # Decoder MLP + Deconv
        # concat z (2) with label embedding (16) ⇒ Linear(18→256)→ReLU
        # Linear(256→128·7·7)→ReLU → reshape to (128,7,7)
        self.dec_fc1 = nn.Sequential(
            nn.Linear(latent_dim + label_emb_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.dec_fc2 = nn.Sequential(
            nn.Linear(256, enc_flatten_size),
            nn.ReLU(inplace=True),
        )
        # ConvT(128→64, k=4, s=2, p=1)→ReLU (7→14)
        # ConvT(64→32, k=4, s=2, p=1)→ReLU (14→28)
        # Conv(32→1, k=3, s=1, p=1) (logits; no sigmoid)
        self.dec_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
        )

        # Init weights
        self.apply(init_weights_small)
        # Zero-init only final decoder conv (the last conv in dec_deconv is Conv2d with out_channels=1)
        # Find last conv and zero-init
        last_conv = None
        for m in reversed(list(self.dec_deconv)):
            if isinstance(m, nn.Conv2d):
                last_conv = m
                break
        if last_conv is not None:
            nn.init.zeros_(last_conv.weight)
            if last_conv.bias is not None:
                nn.init.zeros_(last_conv.bias)

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B,1,28,28)
        y: (B,) long labels
        returns mu (B,latent), logvar (B,latent)
        """
        emb = self.label_emb(y)  # (B,16)
        h = self.enc_conv(x)
        h = h.reshape(h.size(0), -1)
        h = torch.cat([h, emb], dim=1)
        h = self.enc_fc(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        # clamp logvar to [-8, 8]
        logvar = torch.clamp(logvar, -8.0, 8.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        returns logits of reconstructed image (before sigmoid): (B,1,28,28)
        """
        emb = self.label_emb(y)
        h = torch.cat([z, emb], dim=1)
        h = self.dec_fc1(h)
        h = self.dec_fc2(h)
        h = h.view(h.size(0), 128, 7, 7)
        logits = self.dec_deconv(h)
        return logits

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, y)
        return logits, mu, logvar

# -------------------------
# Loss helpers
# -------------------------
def loss_components(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor):
    """
    logits: (B,1,28,28) raw outputs
    x: (B,1,28,28) in [0,1]
    mu, logvar: (B,latent)
    returns: recon_per_sample, kl_per_sample, total_per_sample
    """
    B = x.size(0)
    # BCEWithLogits reduction sum across all elements (per-batch sum)
    bce_sum = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")  # sum over batch and pixels
    # per-sample recon: divide by B to get mean per-sample sum over pixels (so units ~784)
    recon_per_sample = bce_sum / B

    # KL per sample: 0.5 * sum(mu^2 + var - 1 - logvar)  (sum over latent dims)
    var = torch.exp(logvar)
    kl_per_sample = 0.5 * torch.sum(mu * mu + var - 1.0 - logvar, dim=1)  # (B,)
    kl_per_sample = kl_per_sample.mean()  # average over batch

    return recon_per_sample, kl_per_sample

# -------------------------
# Data
# -------------------------
def get_dataloaders(batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),  # yields [0,1]
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader

# -------------------------
# Training loop
# -------------------------
def train_epoch(model: nn.Module, loader: DataLoader, optimizer, beta_eff: float, device: torch.device):
    model.train()
    running_recon = 0.0
    running_kl = 0.0
    running_loss = 0.0
    cnt = 0
    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits, mu, logvar = model(x, y)
        recon_per_sample, kl_per_sample = loss_components(logits, x, mu, logvar)
        # recon_per_sample and kl_per_sample are averaged per-sample scalars (tensors)
        loss = recon_per_sample + beta_eff * kl_per_sample
        # loss is a scalar tensor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_recon += recon_per_sample.item() * x.size(0)
        running_kl += kl_per_sample.item() * x.size(0)
        running_loss += loss.item() * x.size(0)
        cnt += x.size(0)
    return running_loss / cnt, running_recon / cnt, running_kl / cnt

@torch.no_grad()
def eval_epoch(model: nn.Module, loader: DataLoader, beta_eff: float, device: torch.device):
    model.eval()
    running_recon = 0.0
    running_kl = 0.0
    running_loss = 0.0
    cnt = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits, mu, logvar = model(x, y)
        recon_per_sample, kl_per_sample = loss_components(logits, x, mu, logvar)
        loss = recon_per_sample + beta_eff * kl_per_sample
        running_recon += recon_per_sample.item() * x.size(0)
        running_kl += kl_per_sample.item() * x.size(0)
        running_loss += loss.item() * x.size(0)
        cnt += x.size(0)
    return running_loss / cnt, running_recon / cnt, running_kl / cnt

# -------------------------
# Run training for given beta
# -------------------------
def run_training(beta: float, epochs: int = EPOCHS, warmup_epochs: int = WARMUP_EPOCHS, save_prefix: str = "beta"):
    print(f"\n=== Training with beta={beta} ===")
    train_loader, test_loader = get_dataloaders(BATCH_SIZE)
    model = CVAE(latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)

    history = {
        "train_loss": [],
        "train_recon": [],
        "train_kl": [],
        "val_loss": [],
        "val_recon": [],
        "val_kl": [],
    }

    for epoch in range(1, epochs + 1):
        # compute effective beta with linear warmup
        beta_eff = beta
        if warmup_epochs > 0:
            beta_eff = min(beta, beta * (epoch / max(1, warmup_epochs)))
        # train
        train_loss, train_recon, train_kl = train_epoch(model=model, loader=train_loader,optimizer=optimizer ,beta_eff=beta_eff, device=DEVICE)
        val_loss, val_recon, val_kl = eval_epoch(model=model, loader=test_loader, beta_eff= beta_eff, device=DEVICE)

        history["train_loss"].append(train_loss)
        history["train_recon"].append(train_recon)
        history["train_kl"].append(train_kl)
        history["val_loss"].append(val_loss)
        history["val_recon"].append(val_recon)
        history["val_kl"].append(val_kl)

        if epoch % PRINT_EVERY == 0:
            print(f"Epoch {epoch:02d}/{epochs} | beta_eff={beta_eff:.3f} | "
                  f"train_loss={train_loss:.3f} recon={train_recon:.3f} kl={train_kl:.3f} || "
                  f"val_loss={val_loss:.3f} recon={val_recon:.3f} kl={val_kl:.3f}")

    # Save model
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"{save_prefix}_model.pt"))
    # Save history numpy
    np.savez(os.path.join(RESULTS_DIR, f"{save_prefix}_history.npz"), **history)
    # Plot curves
    plot_history(history, title=f"CVAE β={beta}", filename=os.path.join(RESULTS_DIR, f"{save_prefix}_curves.png"))
    return history

# -------------------------
# Plotting
# -------------------------
def plot_history(history: dict, title: str, filename: str):
    epochs = len(history["train_loss"])
    x = np.arange(1, epochs + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    # total loss
    axes[0].plot(x, history["train_loss"],marker='o', label="train")
    axes[0].plot(x, history["val_loss"], marker='o',label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    # reconstruction
    axes[1].plot(x, history["train_recon"],marker='o', label="train")
    axes[1].plot(x, history["val_recon"], marker='o',label="val")
    axes[1].set_title("Recon (BCE * 784)")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    # KL
    axes[2].plot(x, history["train_kl"], marker='o',label="train")
    axes[2].plot(x, history["val_kl"], marker='o',label="val")
    axes[2].set_title("KL")
    axes[2].set_xlabel("epoch")
    axes[2].legend()

    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.close(fig)

# -------------------------
# Main
# -------------------------
def main():
    # Two runs: beta=1 (baseline) and beta=4 (stronger disentanglement)
    # It's helpful to run them independently (here we run sequentially).
    histories = {}
    for beta in [1.0, 4.0]:
        prefix = f"beta_{int(beta)}"
        histories[beta] = run_training(beta=beta, save_prefix=prefix)
    # Also create a combined figure that overlays metrics for both betas (train/val)
    # Load histories and plot side-by-side comparison
    fig, axes = plt.subplots(3, 1, figsize=(8, 10))
    colors = {1.0: "C0", 4.0: "C1"}
    for beta in [1.0, 4.0]:
        hist = histories[beta]
        epochs = range(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["val_loss"], label=f"val loss β={beta}", color=colors[beta])
        axes[1].plot(epochs, hist["val_recon"], label=f"val recon β={beta}", color=colors[beta])
        axes[2].plot(epochs, hist["val_kl"], label=f"val kl β={beta}", color=colors[beta])
    axes[0].set_title("Validation: Total Loss")
    axes[1].set_title("Validation: Reconstruction")
    axes[2].set_title("Validation: KL")
    for ax in axes:
        ax.legend()
        ax.set_xlabel("Epoch")
    plt.tight_layout()
    combined_file = os.path.join(RESULTS_DIR, "combined_val_curves.png")
    plt.savefig(combined_file)
    print(f"Saved combined validation curves to {combined_file}")
    plt.close(fig)
    print("Finished all runs.")

if __name__ == "__main__":
    main()
