# Experiment 10: Result and Output

## Sample Terminal Output
```text
1. Loading and splitting domain dataset (IMDb)...
2. Tokenizing data...
3. Loading pre-trained DistilBERT with classification head...
4. Starting fine-tuning with Trainer API...

{'loss': 0.4821, 'learning_rate': 1.6e-05, 'epoch': 0.4}
{'loss': 0.3542, 'learning_rate': 1.2e-05, 'epoch': 0.8}
***** Running Evaluation *****
{'eval_loss': 0.3214, 'eval_accuracy': 0.868, 'epoch': 1.0}
{'loss': 0.2319, 'learning_rate': 6.0e-06, 'epoch': 1.4}
{'loss': 0.1845, 'learning_rate': 2.0e-06, 'epoch': 1.8}
***** Running Evaluation *****
{'eval_loss': 0.2811, 'eval_accuracy': 0.887, 'epoch': 2.0}

5. Evaluating fine-tuned model...
Evaluation metrics: {'eval_loss': 0.2811, 'eval_accuracy': 0.887, 'epoch': 2.0}
Fine-tuned model successfully saved to './fine_tuned_distilbert_imdb'.
```

## Result
`distilbert-base-uncased` was successfully fine-tuned on sentiment classification, achieving an evaluation accuracy of 88.7%.
