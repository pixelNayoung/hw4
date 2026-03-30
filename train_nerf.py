"""
Part 2: Train NeRF on Lego Dataset
====================================
Usage:
    python train_nerf.py --data_path data/lego_200x200.npz

Outputs:
    - Images showing training progress
    - Validation PSNR plot
    - Orbit GIF from test camera views
    - Saved model checkpoint
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import math
from PIL import Image

from src.dataset_3d import load_data, RaysData, pixels_to_rays
from src.rendering import sample_along_rays, predict_rgbs
from src.nerf_model import NeRF


# Helpers
def compute_psnr(mse):
    # If MSE is zero or negative, return infinite PSNR
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)  # Standard PSNR formula


@torch.no_grad()
def render_image(model, c2w, K, H, W, near, far, num_samples, device):
    """Render a full image from a camera pose (used for validation/test)"""
    model.eval()  # Switch model to evaluation mode

    # Create pixel grid (center of each pixel)
    us = torch.arange(W, dtype=torch.float32, device=device) + 0.5
    vs = torch.arange(H, dtype=torch.float32, device=device) + 0.5

    # Form meshgrid of pixel coordinates
    grid_v, grid_u = torch.meshgrid(vs, us, indexing="ij")

    # Flatten grid into (num_pixels, 2)
    uvs = torch.stack([grid_u.reshape(-1), grid_v.reshape(-1)], dim=-1)

    # Convert pixel coordinates into ray origins and directions
    r_os, r_ds = pixels_to_rays(K.to(device), c2w.to(device), uvs, device=device)

    r_os = r_os.to(torch.float32)  # float32 precision
    r_ds = r_ds.to(torch.float32)

    # Process rays in chunks to avoid running out of memory
    chunk = 4096
    all_rgb = []
    for i in range(0, r_os.shape[0], chunk):

        # Sample 3D points along each ray
        pts = sample_along_rays(
            r_os[i : i + chunk],
            r_ds[i : i + chunk],
            near=near,
            far=far,
            num_samples_along_ray=num_samples,
            perturb=False,
            device=device,
        )

        # Predict RGB values for sampled points
        rgb = predict_rgbs(
            model,
            pts,
            r_ds[i : i + chunk],
            near=near,
            far=far,
            num_samples_along_ray=num_samples,
        )
        all_rgb.append(rgb)

    # Combine all chunks and reshape back into image format
    return torch.cat(all_rgb, dim=0).reshape(H, W, 3).cpu().numpy()


@torch.no_grad()
def validate(model, images_val, c2ws_val, K, H, W, near, far, num_samples, device):
    """Compute average PSNR across the validation set"""
    psnrs = []
    for i in range(len(images_val)):
        # Render predicted image
        rendered = render_image(
            model, c2ws_val[i], K, H, W, near, far, num_samples, device
        )
        gt = images_val[i].cpu().numpy()  # Ground truth image

        # Compute MSE and convert to PSNR
        mse = np.mean((rendered - gt) ** 2)
        psnrs.append(compute_psnr(mse))
    return np.mean(psnrs)


# Main Training
def main():
    import argparse  # Argument parsing for training configuration

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/lego_200x200.npz")

    # Training hyperparameters
    parser.add_argument("--num_iterations", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-4)

    # Ray sampling bounds
    parser.add_argument("--near", type=float, default=2.0)
    parser.add_argument("--far", type=float, default=6.0)

    # Number of samples per ray
    parser.add_argument("--num_samples", type=int, default=64)

    parser.add_argument("--output_dir", type=str, default="part2_results")
    args = parser.parse_args()

    # device = "cpu"
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("Loading data...")
    images_train, c2ws_train, images_val, c2ws_val, c2ws_test, K = load_data(
        args.data_path
    )

    # Extract image resolution
    H, W = images_train.shape[1], images_train.shape[2]
    print(
        f"Train: {images_train.shape[0]}, Val: {images_val.shape[0]}, Test cams: {c2ws_test.shape[0]}"
    )

    # Create ray dataset
    print("Precomputing rays...")
    dataset = RaysData(
        images_train.to(device),
        K.to(device),
        c2ws_train.to(device),
        device=device,
    )
    print(f"Total rays: {len(dataset):,}")

    # Initialize model
    model = NeRF().to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    # Training loop
    train_losses = []
    val_psnrs = []
    val_iters = []
    saved_renders = {}
    render_idx = 0  # which val image to render for progression

    print(
        f"\nTraining: {args.num_iterations} iters, batch={args.batch_size}, lr={args.lr}"
    )
    print(f"near={args.near}, far={args.far}, samples/ray={args.num_samples}")

    model.train()
    for it in range(1, args.num_iterations + 1):
        r_os, r_ds, gt_rgbs = dataset.sample_rays(args.batch_size)

        pts = sample_along_rays(
            r_os,
            r_ds,
            near=args.near,
            far=args.far,
            num_samples_along_ray=args.num_samples,
            perturb=True,
            device=device,
        )

        pred_rgbs = predict_rgbs(
            model,
            pts,
            r_ds,
            near=args.near,
            far=args.far,
            num_samples_along_ray=args.num_samples,
        )

        loss = loss_fn(pred_rgbs, gt_rgbs)

        # Backpropagation step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track training loss
        mse = loss.item()
        train_losses.append(mse)

        # Print training status every 50 iterations
        if it % 50 == 0:
            print(
                f"Iter {it:5d} | Loss: {mse:.6f} | Train PSNR: {compute_psnr(mse):.2f}"
            )

        # Run validation every 200 iterations
        if it % 200 == 0:
            vp = validate(
                model,
                images_val,
                c2ws_val,
                K,
                H,
                W,
                args.near,
                args.far,
                args.num_samples,
                device,
            )
            val_psnrs.append(vp)
            val_iters.append(it)
            print(f"  >>> Val PSNR: {vp:.2f}")
            model.train()  # Back to training mode

        # Save intermediate render
        if it % 500 == 0 or it == 1:
            img = render_image(
                model,
                c2ws_val[render_idx],
                K,
                H,
                W,
                args.near,
                args.far,
                args.num_samples,
                device,
            )
            saved_renders[it] = img
            plt.imsave(
                os.path.join(args.output_dir, f"render_{it:05d}.png"),
                np.clip(img, 0, 1),
            )
            model.train()

    # Save training progression visualization
    iters = sorted(saved_renders.keys())
    fig, axes = plt.subplots(1, len(iters) + 1, figsize=(3 * (len(iters) + 1), 3))

    # Ground truth image
    axes[0].imshow(images_val[render_idx].cpu().numpy())
    axes[0].set_title("GT")
    axes[0].axis("off")

    # Rendered outputs at different iterations
    for i, it in enumerate(iters):
        axes[i + 1].imshow(np.clip(saved_renders[it], 0, 1))
        axes[i + 1].set_title(f"Iter {it}")
        axes[i + 1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "training_progression.png"), dpi=150)
    plt.close()

    # Plot validation PSNR curve
    plt.figure(figsize=(8, 5))
    plt.plot(val_iters, val_psnrs, "b-o")
    plt.xlabel("Iteration")
    plt.ylabel("PSNR (dB)")
    plt.title("Validation PSNR")
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "val_psnr.png"), dpi=150)
    plt.close()

    # Plot training loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses)
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "train_loss.png"), dpi=150)
    plt.close()

    # Orbit GIF from test cameras
    print("\nRendering test orbit...")
    test_frames = []
    for i in range(c2ws_test.shape[0]):
        frame = render_image(
            model, c2ws_test[i], K, H, W, args.near, args.far, args.num_samples, device
        )
        frame_u8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        test_frames.append(frame_u8)
        if (i + 1) % 10 == 0:
            print(f"  Frame {i+1}/{c2ws_test.shape[0]}")

    gif_path = os.path.join(args.output_dir, "lego_orbit.gif")
    pil_frames = [Image.fromarray(f) for f in test_frames]
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:], duration=100, loop=0
    )
    print(f"Saved orbit GIF: {gif_path}")

    # Save trained model
    torch.save(model.state_dict(), os.path.join(args.output_dir, "nerf_model.pth"))
    print(f"\nDone! Final Val PSNR: {val_psnrs[-1]:.2f}" if val_psnrs else "Done!")


if __name__ == "__main__":
    main()
