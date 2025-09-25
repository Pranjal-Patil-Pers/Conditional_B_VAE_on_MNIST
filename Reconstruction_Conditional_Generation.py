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

# -------------------------
# Reconstruction
# -------------------------
@torch.no_grad()
def reconstruct_test_images(model, test_loader, device, num_images=8):
    x_batch, y_batch = next(iter(test_loader))
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    logits, mu, logvar = model(x_batch, y_batch)
    x_recon = torch.sigmoid(logits)

    fig, axes = plt.subplots(2, num_images, figsize=(num_images*2,4))
    for i in range(num_images):
        axes[0,i].imshow(x_batch[i,0].cpu(), cmap='gray')
        axes[0,i].axis('off')
        axes[0,i].set_title(f"Input test images (subset) {y_batch[i].item()}")
        axes[1,i].imshow(x_recon[i,0].cpu(), cmap='gray')
        axes[1,i].axis('off')
        axes[1,i].set_title("CVAE reconstructions of the inputs")
    plt.tight_layout()
    filename="./results/reconstruct_test_images.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.show()

# -------------------------
# Conditional generation
# -------------------------
@torch.no_grad()
def generate_conditional(model, device, labels=None, num_samples_per_label=5):
    if labels is None:
        labels = list(range(10))
    all_images = []
    for label in labels:
        z = torch.randn(num_samples_per_label, LATENT_DIM).to(device)
        y = torch.full((num_samples_per_label,), label, dtype=torch.long).to(device)
        logits = model.decode(z, y)
        x_gen = torch.sigmoid(logits)
        all_images.append(x_gen.cpu())
    fig, axes = plt.subplots(len(labels), num_samples_per_label, figsize=(num_samples_per_label*2, len(labels)*2))
    for i, x_gen_label in enumerate(all_images):
        for j in range(num_samples_per_label):
            axes[i,j].imshow(x_gen_label[j,0], cmap='gray')
            axes[i,j].axis('off')
            if j==0:
                axes[i,j].set_title(f"Label {labels[i]}")
    plt.tight_layout()
    filename="./results/generate_conditionals.png"
    plt.savefig(filename)
    print(f"Saved plot to {filename}")
    plt.show()

# -------------------------
# Run
# -------------------------
reconstruct_test_images(model, test_loader, DEVICE, num_images=8)
generate_conditional(model, DEVICE, labels=list(range(10)), num_samples_per_label=5)
