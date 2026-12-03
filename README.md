# Diffusion Visualizer

A Python-based diffusion model visualizer that demonstrates how random noise is transformed into an image through iterative denoising.

Built with PyTorch, Hugging Face Diffusers, and Matplotlib, with support for GPU acceleration through NVIDIA CUDA.

## Features

- Iterative image denoising using DDIM sampling
- Visualization of intermediate generation stages
- Automatic CPU and GPU detection
- Configurable inference steps and random seed
- Automatic saving of generated images
- Command-line interface
- Reproducible image generation with fixed settings

## Technologies

- Python
- PyTorch
- Hugging Face Diffusers
- Matplotlib
- NVIDIA CUDA
- DDPM and DDIM

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/diffusion-visualizer.git
cd diffusion-visualizer
```

Install the required dependencies:

```bash
pip install torch diffusers matplotlib accelerate
```

## Usage

Run the program with default settings:

```bash
python diffusion_visualizer.py
```

Customize the generation process:

```bash
python diffusion_visualizer.py --steps 1000 --seed 102 --device cuda
```

## Configuration

| Argument | Description | Default |
|---|---|---|
| `--steps` | Number of inference steps | 100 |
| `--seed` | Random seed | 102 |
| `--device` | auto, cuda, or cpu | auto |
| `--output` | Output directory | outputs |
| `--no-show` | Disable interactive visualization | False |

## How It Works

1. Load a pretrained diffusion model from Hugging Face.
2. Generate random Gaussian noise.
3. Predict noise using a UNet neural network.
4. Progressively denoise the image using the DDIM scheduler.
5. Capture intermediate stages of the generation process.
6. Visualize and save the results.

## Output

The program generates two files:

- `diffusion_progress.png` — visualization of the denoising stages.
- `generated_image.png` — final generated image.

## Model

This project uses the pretrained `google/ddpm-cat-256` model from Hugging Face.

The purpose of this project is to explore and visualize diffusion inference, rather than train a model from scratch.

## Future Improvements

- Support for additional diffusion models
- Graphical user interface
- Animated denoising visualization
- Performance benchmarking
- Comparison of different sampling algorithms

## License

This project's source code is licensed under the MIT License. Pretrained models remain subject to their respective licenses.
