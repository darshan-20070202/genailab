# Experiment 10: Pseudocode

```text
START
    IMPORT load_dataset, AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

    // 1. Load data
    dataset = load_dataset("imdb")
    train_ds = dataset["train"].select(range(2000))
    test_ds = dataset["test"].select(range(500))

    // 2. Tokenize
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_ds = train_ds.map(lambda x: tokenizer(x["text"], padding="max_length", truncation=True, max_length=128))
    test_ds = test_ds.map(lambda x: tokenizer(x["text"], padding="max_length", truncation=True, max_length=128))

    // 3. Model & Trainer
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    args = TrainingArguments(output_dir="./results", num_train_epochs=2, per_device_train_batch_size=8)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds)

    // 4. Train and save
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained("./fine_tuned_distilbert_imdb")
END
```
