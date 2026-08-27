# Experiment 8: Pseudocode

```text
START
    IMPORT StableDiffusionPipeline, torch FROM diffusers

    // 1. Load pipeline in fp16 precision on GPU
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16
    ).to("cuda")

    // 2. Define text prompt
    prompt = "A futuristic city skyline at sunset, digital art, highly detailed"

    // 3. Run reverse diffusion process
    image = pipe(
        prompt=prompt,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]

    // 4. Save rendered image
    image.save("generated_city.png")
    PRINT "Image saved."
END
```
