from diffusers import StableDiffusionPipeline
import torch

def main():
    model_id = "runwayml/stable-diffusion-v1-5"
    print(f"Loading Stable Diffusion pipeline ({model_id})...")
    
    # Check GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype
    ).to(device)

    # Prompt definition
    prompt = "A futuristic city skyline at sunset, digital art, highly detailed"
    print(f"Prompt: '{prompt}'")
    print(f"Running inference ({30} steps, guidance_scale=7.5) on {device}...")

    image = pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]

    output_path = "generated_city.png"
    image.save(output_path)
    print(f"Success! Image generated and saved as '{output_path}'.")

if __name__ == "__main__":
    main()
