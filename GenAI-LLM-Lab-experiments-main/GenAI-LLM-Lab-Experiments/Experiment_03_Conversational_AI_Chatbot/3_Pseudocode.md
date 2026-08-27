# Experiment 3: Pseudocode

```text
START
    IMPORT AutoModelForCausalLM, AutoTokenizer, torch
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

    chat_history_ids = NULL

    FOR turn = 1 TO 5:
        READ user_input
        IF user_input == "quit" THEN BREAK

        new_input_ids = tokenizer.encode(user_input + eos_token, return_tensors='pt')

        IF chat_history_ids != NULL THEN
            bot_input_ids = CONCATENATE(chat_history_ids, new_input_ids, dim=-1)
        ELSE
            bot_input_ids = new_input_ids
        END IF

        chat_history_ids = model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.9
        )

        response = tokenizer.decode(chat_history_ids[new_tokens], skip_special_tokens=True)
        PRINT "Bot:", response
    END FOR
END
```
