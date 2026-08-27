# Experiment 4: Pseudocode

```text
START
    IMPORT pipeline FROM transformers

    // 1. Text Summarization Pipeline
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    article = "...long passage on Generative AI..."
    summary = summarizer(article, max_length=45, min_length=20, do_sample=False)
    PRINT summary[0]["summary_text"]

    // 2. Extractive QA Pipeline
    qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    question = "What are Large Language Models trained on?"
    answer = qa_pipeline(question=question, context=article)
    PRINT "Answer:", answer["answer"], "Confidence:", answer["score"]
END
```
