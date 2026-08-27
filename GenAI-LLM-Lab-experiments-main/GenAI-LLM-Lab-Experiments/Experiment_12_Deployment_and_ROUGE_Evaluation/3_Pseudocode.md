# Experiment 12: Pseudocode

```text
START
    IMPORT gradio AS gr, pipeline, evaluate

    // 1. Build and Launch Gradio App
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    FUNCTION summarize_text(input_text):
        RETURN summarizer(input_text, max_length=45, min_length=15, do_sample=False)[0]["summary_text"]
    END FUNCTION

    demo = gr.Interface(
        fn=summarize_text,
        inputs=gr.Textbox(lines=8, label="Enter text"),
        outputs=gr.Textbox(label="Summary"),
        title="GenAI Text Summarizer"
    )
    demo.launch(share=True)

    // 2. Quantitative Evaluation
    rouge = evaluate.load("rouge")
    preds = ["AI models generate new content such as text and images."]
    refs = ["Generative AI models are capable of producing new content including text and images."]
    scores = rouge.compute(predictions=preds, references=refs)
    PRINT "ROUGE Scores:", scores
END
```
