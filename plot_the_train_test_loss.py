import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

results_df = pd.read_csv("./data/processed/results_b_vae_eq_1.csv",sep=",")
epochs = len(results_df["train_loss"])
x = np.arange(1, epochs + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
# total loss
axes[0].plot(x, results_df["train_loss"],marker='o', label="train")
axes[0].plot(x, results_df["val_loss"], marker='o',label="val")
axes[0].set_title("Loss")
axes[0].set_xlabel("epoch")
axes[0].legend()
    # reconstruction
axes[1].plot(x, results_df["recon_train"],marker='o', label="train")
axes[1].plot(x, results_df["recon_val"], marker='o',label="val")
axes[1].set_title("Recon (BCE * 784)")
axes[1].set_xlabel("epoch")
axes[1].legend()
    # KL
axes[2].plot(x, results_df["kl_train"], marker='o',label="train")
axes[2].plot(x, results_df["kl_val"], marker='o',label="val")
axes[2].set_title("KL")
axes[2].set_xlabel("epoch")
axes[2].legend()

fig.suptitle("CVAE β=1")
plt.tight_layout(rect=[0, 0, 1, 0.96])
filename="./results/results_b_vae_eq_1.png"
plt.savefig(filename)
print(f"Saved plot to {filename}")
plt.close(fig)