import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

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
model = CVAE(latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM).to(DEVICE)
model.load_state_dict(torch.load("./results/beta_1_model.pt", map_location=DEVICE))
model.eval()


@torch.no_grad()
def plot_latent_space(model, test_loader, device, num_samples=1000, title="2-D Latent (color=digit)"):
    """
    Encode test images into 2-D latent vectors and plot scatter plot colored by label.
    """
    model.eval()
    zs = []
    labels = []

    total_collected = 0
    for x_batch, y_batch in test_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        mu, logvar = model.encode(x_batch, y_batch)  # get latent mean
        zs.append(mu.cpu())
        labels.append(y_batch.cpu())
        total_collected += x_batch.size(0)
        if total_collected >= num_samples:
            break

    zs = torch.cat(zs, dim=0)[:num_samples]
    labels = torch.cat(labels, dim=0)[:num_samples]
    beta=1 if model==model_beta1 else 4
    plt.figure(figsize=(8,6))
    scatter = plt.scatter(zs[:,0], zs[:,1], c=labels, cmap='tab10', s=10, alpha=0.7)
    plt.colorbar(scatter, ticks=range(10) )
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.title(title)
    filename=f"./results/latent_space_visualization_with_β_{beta}.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.grid(True)
    plt.show()


# Load β=1 model
model_beta1 = CVAE(latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM).to(DEVICE)
model_beta1.load_state_dict(torch.load("./results/beta_1_model.pt", map_location=DEVICE))
plot_latent_space(model_beta1, test_loader, DEVICE, num_samples=1000, title="2-D Latent (color=digit, β=1)")

# Load β=4 model
model_beta4 = CVAE(latent_dim=LATENT_DIM, label_emb_dim=LABEL_EMB_DIM).to(DEVICE)
model_beta4.load_state_dict(torch.load("./results/beta_4_model.pt", map_location=DEVICE))
plot_latent_space(model_beta4, test_loader, DEVICE, num_samples=1000, title="2-D Latent (color=digit, β=4)")
