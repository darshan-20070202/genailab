# Experiment 5: Algorithm and Procedure

## Algorithm

### Part A: Sentiment Analysis
1. Load `pipeline("sentiment-analysis")` with the default SST-2 fine-tuned model.
2. Pass candidate customer review strings.
3. Extract predicted binary sentiment label (`POSITIVE`/`NEGATIVE`) and probability score.

### Part B: Zero-Shot Document Classification
1. Load `pipeline("zero-shot-classification", model="facebook/bart-large-mnli")`.
2. Define candidate classification labels (e.g., `["Politics", "Economy", "Sports", "Technology"]`).
3. Pass a target news headline/document to the classifier.
4. Calculate premise-hypothesis entailment logits for each candidate label.
5. Print ranked labels alongside softmax probabilities.
