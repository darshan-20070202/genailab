# Experiment 2: Pseudocode

```text
START
    IMPORT pipeline FROM transformers
    generator = pipeline("text-generation", model="gpt2")

    // 1. Zero-shot prompt
    zero_shot_prompt = "Classify sentiment as Positive or Negative: 'The product quality is excellent!'
Sentiment:"

    // 2. Few-shot prompt
    few_shot_prompt = "Review: 'I loved this movie.'
Sentiment: Positive
Review: 'Slow service.'
Sentiment: Negative
Review: 'The product quality is excellent!'
Sentiment:"

    // 3. Chain-of-Thought prompt
    cot_prompt = "Q: Shop had 15 apples, sold 6, got 10. How many now?
A: Let's think step by step. 15-6=9. 9+10=19. The answer is 19.
Q: Library had 120 books, lent 45, bought 30. How many now?
A: Let's think step by step."

    FOR EACH (name, prompt) IN [(Zero-shot, zero_shot_prompt), (Few-shot, few_shot_prompt), (Chain-of-Thought, cot_prompt)]:
        response = generator(prompt, max_length=length(prompt)+40, do_sample=False)
        PRINT name, response
    END FOR
END
```
