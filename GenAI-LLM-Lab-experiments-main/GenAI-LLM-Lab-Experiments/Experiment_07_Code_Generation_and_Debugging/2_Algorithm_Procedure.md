# Experiment 7: Algorithm and Procedure

## Algorithm
1. **Model Loading**: Initialize `AutoTokenizer` and `AutoModelForCausalLM` with `Salesforce/codegen-350M-mono`.
2. **Inference Function**: Define `generate_code(prompt, max_new_tokens)`:
   - Tokenize prompt string to PyTorch tensor.
   - Run `model.generate()` with deterministic greedy decoding (`do_sample=False`).
   - Decode newly predicted tokens skipping special symbols.
3. **Task 1 - Code Generation**:
   - Provide a natural language prompt with signature: `# Write a Python function to check if a number is prime
def is_prime(n):`.
   - Generate and display the synthesized function body.
4. **Task 2 - Automated Debugging**:
   - Provide a buggy function implementation (e.g., factorial initialized to `result = 0`) with comment `# Fix it`.
   - Run inference to generate the corrected implementation.
