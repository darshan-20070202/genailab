from transformers import pipeline, set_seed

def main():
    # Load the pre-trained GPT-2 text generation pipeline
    print("Loading pre-trained GPT-2 pipeline...")
    generator = pipeline("text-generation", model="gpt2")
    set_seed(42)

    # Input prompt
    prompt = "Artificial Intelligence will transform the future of"

    # Generate text using sampling-based decoding strategies
    outputs = generator(
        prompt,
        max_length=60,
        num_return_sequences=2,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        do_sample=True
    )

    # Display results
    print("
" + "="*50)
    for i, out in enumerate(outputs, 1):
        print(f"--- Generated Text {i} ---")
        print(out["generated_text"])
        print()
    print("="*50)

if __name__ == "__main__":
    main()
