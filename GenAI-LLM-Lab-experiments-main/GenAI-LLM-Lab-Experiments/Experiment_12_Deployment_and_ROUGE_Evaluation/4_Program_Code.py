import gradio as gr
from transformers import pipeline
import evaluate

def main():
    print("="*60)
    print("1. BUILDING AND LAUNCHING GRADIO WEB SERVICE")
    print("="*60)
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

    def summarize_text(input_text):
        if not input_text.strip():
            return "Please provide valid input text."
        result = summarizer(input_text, max_length=45, min_length=15, do_sample=False)
        return result[0]["summary_text"]

    demo = gr.Interface(
        fn=summarize_text,
        inputs=gr.Textbox(lines=8, label="Enter Text to Summarize"),
        outputs=gr.Textbox(label="Generated Summary"),
        title="GenAI Text Summarizer",
        description="A cloud-deployable Generative AI summarization application built with Gradio."
    )
    
    # Launch interface
    print("Launching Gradio interface...")
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860, prevent_thread_lock=True)
    print("Gradio local endpoint: http://127.0.0.1:7860")

    print("
" + "="*60)
    print("2. QUANTITATIVE EVALUATION WITH ROUGE METRICS")
    print("="*60)
    rouge = evaluate.load("rouge")
    
    generated_summaries = [
        "AI models generate new content such as text and images."
    ]
    reference_summaries = [
        "Generative AI models are capable of producing new content including text and images."
    ]

    scores = rouge.compute(predictions=generated_summaries, references=reference_summaries)
    print("Evaluation Results:")
    for metric, score in scores.items():
        print(f"  - {metric:10s}: {score:.4f}")

if __name__ == "__main__":
    main()
