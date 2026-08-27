# Experiment 7: Pseudocode

```text
START
    IMPORT AutoTokenizer, AutoModelForCausalLM FROM transformers
    tokenizer = AutoTokenizer.from_pretrained("Salesforce/codegen-350M-mono")
    model = AutoModelForCausalLM.from_pretrained("Salesforce/codegen-350M-mono")

    FUNCTION generate_code(prompt, max_new_tokens):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        output = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
        RETURN tokenizer.decode(output[0], skip_special_tokens=True)
    END FUNCTION

    // 1. Code Synthesis
    prompt1 = "# Write a Python function to check if a number is prime
def is_prime(n):"
    PRINT generate_code(prompt1, 80)

    // 2. Code Debugging
    buggy_code = "# Buggy factorial. Fix it.
def factorial(n):
    result = 0
    for i in range(1, n+1):
        result = result * i
    return result
# Corrected function:
def factorial_fixed(n):"
    PRINT generate_code(buggy_code, 60)
END
```
