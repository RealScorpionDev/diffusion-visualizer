## Installation

Clone the repository:

```bash
git clone https://github.com/RealScorpionDev/diffusion-visualizer.git
cd diffusion-visualizer
```

Install all required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run with default settings:

```bash
python diffusion_visualizer.py
```

Run with custom settings:

```bash
python diffusion_visualizer.py --steps 1000 --seed 102 --device cuda
```

### GPU Support

For NVIDIA GPU acceleration, a CUDA-enabled version of
PyTorch is required.

Visit https://pytorch.org/get-started/locally/ for
installation instructions.

CPU inference is also supported.

## Example Output

### Diffusion Process

![Diffusion Progress](Examples/diffusion_progress.png)

### Final Generated Image

![Generated Image](Examples/generated_image.png)
