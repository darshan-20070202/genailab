from transformers import pipeline
from diffusers import StableDiffusionPipeline
from gtts import gTTS
import torch

def main():
    topic = "The benefits of renewable energy"
    print(f"Initiating multimedia content generation for topic: '{topic}'
")

    # 1. Text Generation (FLAN-T5)
    print("1. Generating article text with FLAN-T5...")
    text_generator = pipeline("text2text-generation", model="google/flan-t5-base")
    text_prompt = f"Write a short, engaging paragraph about: {topic}"
    generated_text = text_generator(text_prompt, max_length=80)[0]["generated_text"]
    print("--- Generated Text ---")
    print(generated_text)
    print()

    # 2. Image Generation (Stable Diffusion)
    print("2. Generating illustration with Stable Diffusion...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    image_prompt = f"An illustration representing {topic}, digital art, highly detailed"
    sd_pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=dtype
    ).to(device)
    
    image = sd_pipe(image_prompt, num_inference_steps=25).images[0]
    image_path = "content_image.png"
    image.save(image_path)
    print(f"Illustration saved as '{image_path}'
")

    # 3. Audio Generation (gTTS)
    print("3. Converting text to spoken audio narration (gTTS)...")
    tts = gTTS(text=generated_text, lang="en")
    audio_path = "content_audio.mp3"
    tts.save(audio_path)
    print(f"Audio narration saved as '{audio_path}'
")

    print("="*60)
    print("MULTIMEDIA PACKAGE COMPLETED SUCCESSFULLY!")
    print("Artifacts: [Text Paragraph, content_image.png, content_audio.mp3]")
    print("="*60)

if __name__ == "__main__":
    main()
