# Experiment 8: Algorithm and Procedure

## Algorithm
1. **Pipeline Instantiation**: Import `StableDiffusionPipeline` from `diffusers` and load `runwayml/stable-diffusion-v1-5` with `torch.float16`.
2. **Device Allocation**: Move the pipeline to the CUDA GPU device (`pipe.to("cuda")`).
3. **Prompt Specification**: Formulate a descriptive text prompt detailing subject, style, lighting, and rendering fidelity.
4. **Sampling & Guidance Parameter Setup**:
   - `num_inference_steps`: 30 (controls denoising iterations).
   - `guidance_scale`: 7.5 (Classifier-Free Guidance weight $w$).
5. **Reverse Denoising Process**: Generate image tensor iteratively from initial Gaussian noise latent representation.
6. **Export**: Extract PIL Image object from the output dictionary and save to disk (`image.save("generated_city.png")`).
