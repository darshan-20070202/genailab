# Experiment 12: Algorithm and Procedure

## Algorithm

### Part A: Web Service Deployment
1. Initialize text summarization pipeline with `facebook/bart-large-cnn`.
2. Define inference wrapper `summarize_text(input_text)`.
3. Wrap inference function in `gr.Interface(fn=summarize_text, inputs=gr.Textbox(...), outputs=gr.Textbox(...))`.
4. Launch local server and create public tunnel with `demo.launch(share=True)`.

### Part B: ROUGE Metric Evaluation
1. Load ROUGE metric evaluator: `evaluate.load("rouge")`.
2. Define lists of candidate predictions and ground-truth references.
3. Compute metrics with `rouge.compute(predictions=..., references=...)`.
4. Output and interpret ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
