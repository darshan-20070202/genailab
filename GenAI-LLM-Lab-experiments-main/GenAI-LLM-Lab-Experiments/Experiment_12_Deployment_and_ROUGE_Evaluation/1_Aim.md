# Experiment 12: Gradio Deployment and ROUGE Evaluation

## Aim
To deploy a text summarization Generative AI web service using Gradio and quantitatively evaluate output quality using ROUGE n-gram overlap metrics.

## Objectives
- Deploy interactive web UI using Gradio `Interface`.
- Enable cloud-sharing links (`share=True`).
- Compute quantitative evaluation metrics (`ROUGE-1`, `ROUGE-2`, `ROUGE-L`, `ROUGE-Lsum`) against ground-truth references using the `evaluate` library.

## Software Requirements
- Python 3.9+
- `gradio`, `transformers`, `evaluate`, `rouge_score`
