# Experiment 1: Pseudocode

```text
START
    IMPORT pipeline, set_seed FROM transformers

    // 1. Initialize text generation pipeline with GPT-2
    generator = pipeline("text-generation", model="gpt2")
    
    // 2. Set seed for reproducibility
    CALL set_seed(42)

    // 3. Define input prompt
    prompt = "Artificial Intelligence will transform the future of"

    // 4. Generate sequences using nucleus and top-k sampling
    outputs = generator(
        prompt,
        max_length = 60,
        num_return_sequences = 2,
        temperature = 0.8,
        top_k = 50,
        top_p = 0.95,
        do_sample = True
    )

    // 5. Output generated candidates
    FOR EACH output IN outputs:
        PRINT output["generated_text"]
    END FOR
END
```
