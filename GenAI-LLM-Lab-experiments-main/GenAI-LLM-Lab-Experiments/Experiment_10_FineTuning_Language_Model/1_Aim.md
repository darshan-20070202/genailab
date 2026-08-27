# Experiment 10: Fine-Tuning DistilBERT on Domain Data

## Aim
To fine-tune a pre-trained `distilbert-base-uncased` language model on a domain-specific text classification dataset (IMDb Sentiment) using the Hugging Face `Trainer` API.

## Objectives
- Apply transfer learning to adapt foundation models to downstream domain classification.
- Tokenize and batch text corpora with dynamic padding and truncation.
- Optimize classification head weights using AdamW with cross-entropy loss.
- Evaluate validation accuracy and save model checkpoints.

## Software Requirements
- Python 3.9+
- `transformers`, `datasets`, `torch`, `scikit-learn`
