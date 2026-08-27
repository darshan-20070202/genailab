from transformers import pipeline

def main():
    print("="*60)
    print("PART 1: ABSTRACTIVE TEXT SUMMARIZATION (BART)")
    print("="*60)
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    
    article = """Generative AI refers to a class of artificial intelligence models capable of
producing new content such as text, images, audio, and video. Large Language Models (LLMs)
such as GPT and LLAMA are trained on massive text corpora and can perform a wide range of
natural language tasks including translation, summarization, and question answering. These
models are increasingly being deployed in industry applications ranging from customer support
to software development, transforming how humans interact with machines."""

    summary = summarizer(article, max_length=45, min_length=20, do_sample=False)
    print("Original Article Length:", len(article.split()), "words")
    print("Summary:
", summary[0]["summary_text"])

    print("
" + "="*60)
    print("PART 2: EXTRACTIVE QUESTION ANSWERING (DistilBERT)")
    print("="*60)
    qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    
    question = "What are Large Language Models trained on?"
    answer = qa(question=question, context=article)
    
    print("Question:", question)
    print("Answer:", answer["answer"])
    print("Confidence Score:", round(answer["score"], 4))
    print("Span Position:", (answer["start"], answer["end"]))

if __name__ == "__main__":
    main()
