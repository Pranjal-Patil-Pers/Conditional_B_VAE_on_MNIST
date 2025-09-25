# Conditional β-VAE on MNIST

This repository contains a **Conditional Variational Autoencoder (CVAE)** implementation with β-VAE regularization for the **MNIST dataset**, including training, reconstructions, conditional generation, latent space analysis, and latent traversals/manifolds.

---

## Features

- **Conditional VAE with 2-D latent space**
  - Label embedding: `{0,...,9} → R16`
  - Encoder: CNN + MLP heads for μ and log σ²
  - Decoder: MLP + deconvolutions
- **β-VAE training**
  - β = 1 (baseline) and β = 4 (strong disentanglement)
  - Linear warmup of β during the first 8 epochs
- **Training & evaluation**
  - BCE + KL divergence loss
  - AdamW optimizer with gradient clipping
  - Plot training & validation curves
- **Reconstructions & conditional generation**
  - Reconstruct test images and compare with inputs
  - Sample digits from prior conditioned on labels
- **Latent space analysis**
  - 2-D latent scatter plots color-coded by digit
  - Latent traversals along z[0] and z[1]
  - Latent manifold visualization for a fixed label

---

## Directory Structure

Conditional_B_VAE_on_MNIST/
├── CVAE_BVAE_Implementation_Training.py
├── Reconstruction_Conditional_Generation.py
├── Reconstruction_conditional_Grid_Generation.py
├── Latent_Space_Visualization.py
├── Latent_Traversals_and_Manifolds.py
├── plot_the_train_test_loss.py
├── data/
├── results/
├── .git/
└── .idea/


---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/Conditional_BVAE_on_MNIST.git
cd Conditional_BVAE_on_MNIST
```
2. Install dependencies:
```bash
pip install torch torchvision matplotlib numpy
```

---
Training

Train a β-VAE on MNIST:
```python
python CVAE_BVAE_Implementation_Training.py
```
---
All the models, results and plots are stored under the ./results folder. Please feel free to take a look.

License

MIT License

---

