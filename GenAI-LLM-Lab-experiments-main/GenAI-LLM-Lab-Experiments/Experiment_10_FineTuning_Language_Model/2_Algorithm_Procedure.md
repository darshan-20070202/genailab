# Experiment 10: Algorithm and Procedure

## Algorithm
1. **Dataset Loading**: Load the `imdb` movie review dataset via `datasets.load_dataset("imdb")`. Subsample 2000 train and 500 test samples.
2. **Tokenization**: Initialize `AutoTokenizer.from_pretrained("distilbert-base-uncased")`. Apply mapping with `padding="max_length"`, `truncation=True`, `max_length=128`.
3. **Model Initialization**: Load `AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)`.
4. **Training Configuration**: Define `TrainingArguments`:
   - `num_train_epochs`: 2
   - `per_device_train_batch_size`: 8
   - `per_device_eval_batch_size`: 8
   - `eval_strategy`: "epoch"
   - `logging_steps`: 50
5. **Metric Function**: Define `compute_metrics` calculating classification accuracy via `sklearn.metrics.accuracy_score`.
6. **Training Execution**: Initialize `Trainer` and execute `trainer.train()`.
7. **Evaluation & Export**: Compute final evaluation metrics and save fine-tuned model via `model.save_pretrained("./fine_tuned_distilbert_imdb")`.
