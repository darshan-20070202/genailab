# Experiment 2: Algorithm and Procedure

## Algorithm
1. **Model Loading**: Initialize the text-generation pipeline with a foundation model.
2. **Zero-Shot Prompt Design**:
   - Construct an instruction-only prompt with no demonstrations (e.g., sentiment categorization task).
3. **Few-Shot Prompt Design**:
   - Construct a prompt with 2-3 input-output exemplar pairs demonstrating label assignment conventions, followed by the target unlabelled instance.
4. **Chain-of-Thought (CoT) Prompt Design**:
   - Create a reasoning problem exemplar that explicitly models intermediate calculation steps (`"Let's think step by step. 15 - 6 = 9. 9 + 10 = 19. The answer is 19."`).
   - Append the target multi-step question.
5. **Inference Execution**: Pass each formulated prompt to the model with deterministic greedy decoding (`do_sample=False`).
6. **Comparison & Evaluation**: Record, parse, and analyze outputs across prompting paradigms for syntactic adherence and reasoning fidelity.
