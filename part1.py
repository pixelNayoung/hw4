"""
Part 1: Fit a Neural Field to a 2D Image
==========================================
Usage:
    python part1_neural_field_2d.py test_image.jpg

Outputs:
    - Intermediate reconstruction images during training
    - PSNR curve showing training progress
    - A 2x2 comparison grid (different PE frequencies and model widths)
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import math


# Positional encoding
class PositionalEncoding(nn.Module):
    """
    Expands input coordinates by adding sinusoidal features at multiple frequencies.
    Essentially: [x, sin(2^0*pi*x), cos(2^0*pi*x), ..., sin(2^(L-1)*pi*x), cos(...)]
    """

    def __init__(self, input_dim: int, L: int = 10):
        super().__init__()
        self.L = L
        self.output_dim = input_dim * (1 + 2 * L)

    def forward(self, x):
        encoded = [x]
        for l in range(self.L):
            freq = 2.0**l * math.pi
            encoded.append(torch.sin(freq * x))
            encoded.append(torch.cos(freq * x))
        return torch.cat(encoded, dim=-1)


# MLP that maps (u, v) coordinates to RGB values
class NeuralField2D(nn.Module):
    def __init__(self, pe_L=10, width=256):
        super().__init__()
        self.pe = PositionalEncoding(input_dim=2, L=pe_L)
        self.mlp = nn.Sequential(
            nn.Linear(self.pe.output_dim, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 3),
            nn.Sigmoid(),
        )

    def forward(self, coords):
        return self.mlp(self.pe(coords))


# Dataset wrapper for a single image
class ImageDataset:
    def __init__(self, image_path, device="cuda"):
        img = np.array(Image.open(image_path).convert("RGB")).astype(np.float32) / 255.0
        self.H, self.W = img.shape[:2]
        self.device = device

        ys, xs = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing="ij")
        coords = np.stack([xs / self.W, ys / self.H], axis=-1)

        self.all_coords = torch.tensor(
            coords.reshape(-1, 2), dtype=torch.float32, device=device
        )
        self.all_colors = torch.tensor(
            img.reshape(-1, 3), dtype=torch.float32, device=device
        )
        self.num_pixels = self.H * self.W
        self.image_np = img

    def sample(self, batch_size):
        idx = torch.randint(0, self.num_pixels, (batch_size,), device=self.device)
        return self.all_coords[idx], self.all_colors[idx]


# Convert MSE → PSNR
def compute_psnr(mse):
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


# Render the full image by querying the model over all pixels
def render_full(model, dataset):
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, dataset.num_pixels, 50000):
            preds.append(model(dataset.all_coords[i : i + 50000]))
        img = torch.cat(preds).reshape(dataset.H, dataset.W, 3).cpu().numpy()
    model.train()
    return np.clip(img, 0, 1)


# Main training loop
def train(
    image_path,
    device="cuda",
    lr=1e-2,
    num_iters=3000,
    batch_size=10000,
    pe_L=10,
    width=256,
    output_dir="part1_results",
):
    os.makedirs(output_dir, exist_ok=True)

    dataset = ImageDataset(image_path, device)
    model = NeuralField2D(pe_L=pe_L, width=width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print(f"Image: {dataset.H}x{dataset.W}, PE L={pe_L}, width={width}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    psnrs = []
    saved = {}

    model.train()
    for it in range(1, num_iters + 1):
        coords, gt = dataset.sample(batch_size)
        pred = model(coords)
        loss = loss_fn(pred, gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        mse = loss.item()
        psnr = compute_psnr(mse)
        psnrs.append(psnr)

        if it % 100 == 0:
            print(f"Iter {it:5d} | MSE: {mse:.6f} | PSNR: {psnr:.2f}")

        if it % 500 == 0 or it == 1:
            img = render_full(model, dataset)
            saved[it] = img
            plt.imsave(os.path.join(output_dir, f"pred_{it:05d}.png"), img)

    # Final reconstruction
    final = render_full(model, dataset)
    saved[num_iters] = final

    # Training progression plot
    iters = sorted(saved.keys())
    fig, axes = plt.subplots(1, len(iters) + 1, figsize=(3 * (len(iters) + 1), 3))

    # Ground truth image
    axes[0].imshow(dataset.image_np)
    axes[0].set_title("GT")
    axes[0].axis("off")

    # Predicted images at different iterations
    for i, it in enumerate(iters):
        axes[i + 1].imshow(saved[it])
        axes[i + 1].set_title(f"Iter {it}")
        axes[i + 1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "progression.png"), dpi=150)
    plt.close()

    # Plot PSNR over training iterations
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(psnrs) + 1), psnrs)
    plt.xlabel("Iteration")
    plt.ylabel("PSNR (dB)")
    plt.title(f"PSNR (L={pe_L}, W={width}, lr={lr})")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "psnr_curve.png"), dpi=150)
    plt.close()

    print(f"Final PSNR: {psnrs[-1]:.2f}")
    return model, psnrs


# Run a small hyperparameter sweep (2x2 grid)
def run_grid(image_path, device="cuda"):
    """2x2 grid: 2 PE frequencies x 2 widths"""
    pe_Ls = [2, 10]
    widths = [32, 256]
    results = {}

    for L in pe_Ls:
        for W in widths:
            print(f"\n{'='*40}\nL={L}, W={W}\n{'='*40}")
            model, psnrs = train(
                image_path,
                device,
                num_iters=2000,
                pe_L=L,
                width=W,
                output_dir=f"part1_results/L{L}_W{W}",
            )

            # Store final reconstruction and PSNR
            ds = ImageDataset(image_path, device)
            results[(L, W)] = {"image": render_full(model, ds), "psnr": psnrs[-1]}

    # Plot comparison grid
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for i, L in enumerate(pe_Ls):
        for j, W in enumerate(widths):
            r = results[(L, W)]
            axes[i, j].imshow(r["image"])
            axes[i, j].set_title(f"L={L}, W={W}\nPSNR={r['psnr']:.2f}")
            axes[i, j].axis("off")
    plt.suptitle("PE Frequency (L) x Width (W)")
    plt.tight_layout()
    plt.savefig("part1_results/grid.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    import sys

    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    img_path = sys.argv[1] if len(sys.argv) > 1 else "test_image.jpg"

    # Train a single model
    # train(img_path, device)

    # Uncomment this to run the hyperparameter grid
    run_grid(img_path, device)
