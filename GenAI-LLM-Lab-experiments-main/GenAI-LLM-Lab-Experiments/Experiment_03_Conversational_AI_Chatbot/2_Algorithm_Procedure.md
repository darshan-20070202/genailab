# Experiment 3: Algorithm and Procedure

## Algorithm
1. **Model and Tokenizer Initialization**: Instantiate `AutoTokenizer` and `AutoModelForCausalLM` with `microsoft/DialoGPT-medium`.
2. **Context Tensor Initialization**: Define a variable `chat_history_ids = None` to store accumulated conversation tokens.
3. **Dialogue Loop**:
   - Read user input string from the console. If input equals `"quit"`, terminate the session.
   - Encode the user input string into PyTorch tensor tokens, appending `tokenizer.eos_token`.
   - If `chat_history_ids` exists, concatenate new token IDs along dimension `-1`; otherwise, initialize with current tokens.
4. **Response Generation**:
   - Invoke `model.generate()` with parameters `max_length=1000`, `pad_token_id=tokenizer.eos_token_id`, `do_sample=True`, `top_k=50`, `top_p=0.9`.
5. **Token Decoding**: Slice out only the newly generated token IDs (excluding past history) and decode using `tokenizer.decode(..., skip_special_tokens=True)`.
6. **State Update**: Retain the complete sequence in `chat_history_ids` for the next conversational turn.
