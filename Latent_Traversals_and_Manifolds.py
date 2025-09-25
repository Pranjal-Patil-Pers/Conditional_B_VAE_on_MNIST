import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# -------------------------
# Model definition (same as before)
# -------------------------
LATENT_DIM = 2
LABEL_EMB_DIM = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CVAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM):
        super().__init__()
        self.label_emb = nn.Embedding(10, label_emb_dim)
        # Encoder convs
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU()
        )
        enc_flat = 128*7*7
        self.enc_fc = nn.Sequential(nn.Linear(enc_flat + label_emb_dim, 256), nn.ReLU())
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # Decoder
        self.dec_fc1 = nn.Sequential(nn.Linear(latent_dim + label_emb_dim, 256), nn.ReLU())
        self.dec_fc2 = nn.Sequential(nn.Linear(256, enc_flat), nn.ReLU())
        self.dec_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32,1,3,1,1)
        )

    def decode(self, z, y):
        emb = self.label_emb(y)
        h = torch.cat([z, emb], dim=1)
        h = self.dec_fc1(h)
        h = self.dec_fc2(h)
        h = h.view(h.size(0),128,7,7)
        logits = self.dec_deconv(h)
        return logits

    def encode(self, x, y):
        emb = self.label_emb(y)
        h = self.enc_conv(x).view(x.size(0), -1)
        h = torch.cat([h, emb], dim=1)
        h = self.enc_fc(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        logvar = torch.clamp(logvar, -8, 8)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + std*eps

    def forward(self, x, y):
        mu, logvar = self.encode(x,y)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z,y)
        return logits, mu, logvar

# -------------------------
# Load dataset
# -------------------------
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='./data/MNIST/', train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

# -------------------------
# Load trained model
# -------------------------
# β = 1 model
model_beta1 = CVAE(latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM).to(DEVICE)
state_dict = torch.load("./results/beta_1_model.pt", map_location=DEVICE)
model_beta1.load_state_dict(state_dict)  # DO NOT assign back!
model_beta1.eval()

# β = 4 model
model_beta4 = CVAE(latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM).to(DEVICE)
state_dict = torch.load("./results/beta_4_model.pt", map_location=DEVICE)
model_beta4.load_state_dict(state_dict)
model_beta4.eval()

@torch.no_grad()
def latent_traversals(model, device, vary_dim=0, z_range=(-3,3), steps=17):
    """
    Generic latent traversal function.
    - vary_dim: 0 for z[0], 1 for z[1]
    - z_range: range for traversal
    - steps: number of steps in traversal
    """
    model.eval()
    num_digits = 10
    gap = 4
    digit_height = 28 + gap
    digit_width = 28 * steps

    canvas = torch.zeros((digit_height * num_digits, digit_width))
    z_vals = np.linspace(z_range[0], z_range[1], steps)

    for label in range(num_digits):
        for i, val in enumerate(z_vals):
            z = torch.zeros((1, 2), dtype=torch.float32).to(device)  # start with [0,0]
            z[0, vary_dim] = val                                     # vary z[0] or z[1]
            y = torch.tensor([label]).to(device)
            x_dec = torch.sigmoid(model.decode(z, y))[0, 0].cpu()

            # place image reversed horizontally (right→left)
            canvas[label * digit_height : label * digit_height + 28,
                   (steps - i - 1) * 28 : (steps - i) * 28] = x_dec

    plt.figure(figsize=(digit_width/28, num_digits*0.8))
    plt.imshow(canvas, cmap='gray')
    plt.axis('off')
    beta=1 if model==model_beta1 else 4
    plt.title(f"Latent Traversals along z[{vary_dim}] (fixed z[{1-vary_dim}]) around origin (β={beta})",fontsize=18)
    filename=f"./results/latent_traversals_along_z{vary_dim}_kepping_z{1-vary_dim}_fixed_with_β_{beta}.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.show()


@torch.no_grad()
def latent_manifold(model, device, label=9, z_range=(-3,3), steps=20):
    """
    Latent manifold for a fixed digit label.
    Sweeps a 2D latent grid (z0, z1) and visualizes variations.
    """
    model.eval()
    z0_vals = np.linspace(z_range[0], z_range[1], steps)
    z1_vals = np.linspace(z_range[0], z_range[1], steps)

    canvas = torch.zeros((28 * steps, 28 * steps))

    for i, z0 in enumerate(z0_vals):
        for j, z1 in enumerate(z1_vals):
            z = torch.tensor([[z0, z1]], dtype=torch.float32).to(device)
            y = torch.tensor([label]).to(device)
            x_dec = torch.sigmoid(model.decode(z, y))[0, 0].cpu()

            # place image on the canvas
            canvas[i*28:(i+1)*28, j*28:(j+1)*28] = x_dec

    plt.figure(figsize=(steps, steps))
    plt.imshow(canvas, cmap="gray")
    plt.axis("off")
    beta = 1 if model == model_beta1 else 4
    plt.title(
        f"Latent Manifold for label '{label}' over (z0, z1) ∈ [{z_range[0]}, {z_range[1]}]^2 (β={beta})",
        fontsize=16
    )
    filename=f"./results/latent_manifold_for_label_{label}_over_z0_z1_with_β_{beta}.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.show()

# Vary z[0], keep z[1]=0
latent_traversals(model_beta1, DEVICE, vary_dim=0, z_range=(-3,3), steps=17)

# Vary z[1], keep z[0]=0
latent_traversals(model_beta1, DEVICE, vary_dim=1, z_range=(-3,3), steps=17)

# Vary z[0], keep z[1]=0
latent_traversals(model_beta4, DEVICE, vary_dim=0, z_range=(-3,3), steps=17)

# Vary z[1], keep z[0]=0
latent_traversals(model_beta4, DEVICE, vary_dim=1, z_range=(-3,3), steps=17)

latent_manifold(model_beta1, DEVICE, label=9, z_range=(-3,3), steps=20)
latent_manifold(model_beta4, DEVICE, label=9, z_range=(-3,3), steps=20)

