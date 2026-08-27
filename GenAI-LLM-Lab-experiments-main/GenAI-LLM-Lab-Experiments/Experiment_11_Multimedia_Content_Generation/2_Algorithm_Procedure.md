# Experiment 11: Algorithm and Procedure

## Algorithm
1. **Topic Input**: Accept user topic (e.g., `"The benefits of renewable energy"`).
2. **Text Generation**:
   - Pass prompt `"Write a short, engaging paragraph about: {topic}"` to `google/flan-t5-base`.
   - Retrieve synthesized text article.
3. **Image Synthesis**:
   - Construct derived image prompt: `"An illustration representing {topic}, digital art"`.
   - Run `StableDiffusionPipeline` to generate matching visual illustration and save as `content_image.png`.
4. **Audio Narration**:
   - Pass generated text to `gTTS(text=generated_text, lang='en')`.
   - Save synthesized speech audio stream as `content_audio.mp3`.
5. **Package Output**: Output final multi-modal artifacts (text, image, audio).
