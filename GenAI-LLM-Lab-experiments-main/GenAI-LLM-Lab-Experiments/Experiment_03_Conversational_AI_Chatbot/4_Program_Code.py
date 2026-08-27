from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def main():
    print("Loading DialoGPT-medium model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

    chat_history_ids = None
    print("
Chatbot ready! Type 'quit' to exit.")
    print("-" * 50)

    for step in range(5):
        user_input = input(">> User: ")
        if user_input.strip().lower() == "quit":
            print("Exiting conversation. Goodbye!")
            break

        # Encode user input and append end-of-sequence token
        new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt")

        # Append new tokens to chat history
        bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if chat_history_ids is not None else new_input_ids

        # Generate response
        chat_history_ids = model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.9
        )

        # Extract only the newly generated tokens
        response_tokens = chat_history_ids[:, bot_input_ids.shape[-1]:][0]
        response = tokenizer.decode(response_tokens, skip_special_tokens=True)
        print(f"Bot: {response}
")

if __name__ == "__main__":
    main()
