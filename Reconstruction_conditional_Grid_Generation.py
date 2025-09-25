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
def show_input_and_recon(model, test_loader, device, grid_size=8):
    model.eval()
    num_images = grid_size * grid_size

    # Take a batch
    x_batch, y_batch = next(iter(test_loader))
    x_batch, y_batch = x_batch[:num_images].to(device), y_batch[:num_images].to(device)

    # Forward pass
    logits, mu, logvar = model(x_batch, y_batch)
    x_recon = torch.sigmoid(logits)

    # ----------------------------
    # Original images
    # ----------------------------
    canvas_orig = torch.zeros((grid_size*28, grid_size*28))
    for idx in range(num_images):
        r = idx // grid_size
        c = idx % grid_size
        canvas_orig[r*28:(r+1)*28, c*28:(c+1)*28] = x_batch[idx,0].cpu()

    beta = 1 if model == model_beta1 else 4
    plt.figure(figsize=(grid_size*1.5, grid_size*1.5))
    plt.imshow(canvas_orig, cmap='gray')
    plt.axis('off')
    plt.title(f"Input test images (subset) with β={beta}.")
    filename=f"./results/Input_test_images_subset_with_β_{beta}.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.show()

    # ----------------------------
    # Reconstructed images
    # ----------------------------
    canvas_recon = torch.zeros((grid_size*28, grid_size*28))
    for idx in range(num_images):
        r = idx // grid_size
        c = idx % grid_size
        canvas_recon[r*28:(r+1)*28, c*28:(c+1)*28] = x_recon[idx,0].cpu()

    plt.figure(figsize=(grid_size*1.5, grid_size*1.5))
    plt.imshow(canvas_recon, cmap='gray')
    plt.axis('off')
    plt.title(f"CVAE Reconstructions of the inputs with β={beta}.")
    plt.show()

@torch.no_grad()
def sample_from_prior(model, device, num_samples=10, latent_dim=2):
    """
    Generate digits by sampling from prior p(z) ~ N(0,I) and conditioning on labels.
    Produces one row per label (0–9).
    """
    model.eval()
    digit_height, digit_width = 28, 28
    canvas = torch.zeros((digit_height * 10, digit_width * num_samples))

    for label in range(10):
        # sample z ~ N(0, I)
        z = torch.randn(num_samples, latent_dim).to(device)
        y = torch.full((num_samples,), label, dtype=torch.long).to(device)
        x_dec = torch.sigmoid(model.decode(z, y)).cpu()

        for i in range(num_samples):
            canvas[label*digit_height:(label+1)*digit_height,
                   i*digit_width:(i+1)*digit_width] = x_dec[i, 0]

    plt.figure(figsize=(num_samples, 10))
    plt.imshow(canvas, cmap="gray")
    plt.axis("off")
    beta = 1 if model == model_beta1 else 4
    plt.title(
        f"Conditional generation: rows = labels 0–9; columns = samples (z ∼ N(0, I)) with β={beta}.",
        fontsize=16
    )
    filename=f"./results/Conditional_generation_with_β_{beta}.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.show()


show_input_and_recon(model_beta1, test_loader, DEVICE, grid_size=8)
show_input_and_recon(model_beta4, test_loader, DEVICE, grid_size=8)

sample_from_prior(model_beta1, DEVICE, num_samples=16, latent_dim=2)
sample_from_prior(model_beta4, DEVICE, num_samples=16, latent_dim=2)
