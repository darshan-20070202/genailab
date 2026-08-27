# Experiment 5: Sentiment Analysis and Zero-Shot Classification

## Aim
To perform fine-grained sentiment analysis and zero-shot multi-class document classification using pre-trained foundation models.

## Objectives
- Apply fine-tuned sequence classification models (`distilbert-base-uncased-finetuned-sst-2-english`).
- Formulate zero-shot classification as Natural Language Inference (NLI) using `facebook/bart-large-mnli`.
- Evaluate entailment score distributions over candidate topic labels without task-specific retraining.

## Software Requirements
- Python 3.9+
- `transformers`, `torch`
