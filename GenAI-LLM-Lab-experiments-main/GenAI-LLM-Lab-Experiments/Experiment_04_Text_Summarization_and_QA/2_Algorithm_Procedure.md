# Experiment 4: Algorithm and Procedure

## Algorithm

### Part A: Text Summarization
1. Load the `summarization` pipeline specifying `model="facebook/bart-large-cnn"`.
2. Define a multi-sentence contextual document passage.
3. Pass the passage with constraints: `max_length=45`, `min_length=20`, `do_sample=False`.
4. Extract and print the generated abstractive summary.

### Part B: Question-Answering
1. Load the `question-answering` pipeline with `model="distilbert-base-cased-distilled-squad"`.
2. Define context text and a natural language question.
3. Pass `question` and `context` to the QA pipeline.
4. Extract answer text span, start/end token character offsets, and softmax confidence score.
