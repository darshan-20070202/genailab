# Experiment 8: Text-to-Image Generation Using Stable Diffusion

## Aim
To implement an image generation application using the pre-trained diffusion model `runwayml/stable-diffusion-v1-5`.

## Objectives
- Understand forward diffusion (Gaussian noising) and reverse denoising with U-Net architectures.
- Condition image generation on text embeddings using CLIP encoders.
- Configure inference steps, guidance scale ($w$), and save rendered output images.

## Software Requirements
- Python 3.9+
- `diffusers`, `transformers`, `torch`, `accelerate`
- Model: `runwayml/stable-diffusion-v1-5`
- Hardware: CUDA-enabled GPU runtime
