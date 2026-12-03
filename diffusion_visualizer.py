"""Visualize how a pretrained DDPM model transforms noise into an image.

Install: pip install torch diffusers matplotlib accelerate
Example: python diffusion_visualizer.py --steps 100 --seed 102
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from diffusers import DDIMScheduler, UNet2DModel

MODEL_ID = "google/ddpm-cat-256"


def generate_snapshots(model_id, steps, seed, device):
    """Run DDIM inference and capture six evenly spaced denoising stages."""
    model = UNet2DModel.from_pretrained(model_id).to(device).eval()
    scheduler = DDIMScheduler.from_pretrained(model_id)
    if not 1 <= steps <= scheduler.config.num_train_timesteps:
        raise ValueError(
            f"Steps must be between 1 and {scheduler.config.num_train_timesteps}."
        )
    scheduler.set_timesteps(steps, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    size = model.config.sample_size
    height, width = (size, size) if isinstance(size, int) else size
    image = torch.randn(
        (1, model.config.in_channels, height, width),
        generator=generator,
        device=device,
    )
    capture_steps = {1, steps, *(round(steps * i / 5) for i in range(1, 5))}
    snapshots = []

    with torch.inference_mode():
        for step, timestep in enumerate(scheduler.timesteps, start=1):
            predicted_noise = model(image, timestep).sample
            image = scheduler.step(predicted_noise, timestep, image).prev_sample

            if step in capture_steps:
                rgb = ((image[0].permute(1, 2, 0).cpu() + 1) / 2)
                snapshots.append((step, rgb.clamp(0, 1).numpy()))
                print(f"Captured step {step}/{steps}")

    return snapshots


def visualize(snapshots, output, show=True):
    """Save the denoising timeline and final generated image."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        1, len(snapshots), figsize=(3 * len(snapshots), 3.5), squeeze=False
    )

    for axis, (step, rgb) in zip(axes[0], snapshots):
        axis.imshow(rgb)
        axis.set_title(f"Step {step}")
        axis.axis("off")

    figure.suptitle("Diffusion Process: From Noise to Image")
    figure.tight_layout()
    figure.savefig(output / "diffusion_progress.png", dpi=180, bbox_inches="tight")
    plt.imsave(output / "generated_image.png", snapshots[-1][1])
    print(f"Images saved to {output.resolve()}")

    if show:
        plt.show()
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100, help="DDIM inference steps")
    parser.add_argument("--seed", type=int, default=102, help="Random seed")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    if args.steps < 1:
        parser.error("--steps must be positive.")

    print(f"Device: {device} | Seed: {args.seed} | Steps: {args.steps}")
    snapshots = generate_snapshots(MODEL_ID, args.steps, args.seed, device)
    visualize(snapshots, args.output, show=not args.no_show)


if __name__ == "__main__":
    main()
