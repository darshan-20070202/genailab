from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import numpy as np
from sklearn.metrics import accuracy_score

def main():
    print("1. Loading and splitting domain dataset (IMDb)...")
    dataset = load_dataset("imdb")
    small_train = dataset["train"].shuffle(seed=42).select(range(2000))
    small_test = dataset["test"].shuffle(seed=42).select(range(500))

    print("2. Tokenizing data...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = small_train.map(tokenize_function, batched=True)
    test_ds = small_test.map(tokenize_function, batched=True)

    print("3. Loading pre-trained DistilBERT with classification head...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    )

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        logging_steps=50,
        save_strategy="epoch",
        learning_rate=2e-5
    )

    def compute_metrics(pred):
        preds = np.argmax(pred.predictions, axis=1)
        return {"accuracy": accuracy_score(pred.label_ids, preds)}

    print("4. Starting fine-tuning with Trainer API...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics
    )

    trainer.train()

    print("
5. Evaluating fine-tuned model...")
    metrics = trainer.evaluate()
    print("Evaluation metrics:", metrics)

    save_dir = "./fine_tuned_distilbert_imdb"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Fine-tuned model successfully saved to '{save_dir}'.")

if __name__ == "__main__":
    main()
