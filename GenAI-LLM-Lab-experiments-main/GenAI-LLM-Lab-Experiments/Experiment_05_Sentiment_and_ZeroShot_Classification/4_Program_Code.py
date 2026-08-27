from transformers import pipeline

def main():
    print("="*60)
    print("PART 1: SENTIMENT ANALYSIS")
    print("="*60)
    sentiment_analyzer = pipeline("sentiment-analysis")
    reviews = [
        "The new smartphone has an amazing camera and battery life!",
        "The delivery was late and the packaging was damaged."
    ]

    for review in reviews:
        result = sentiment_analyzer(review)[0]
        print(f"Review: {review}")
        print(f"-> Sentiment: {result['label']} (Confidence: {round(result['score'], 4)})
")

    print("="*60)
    print("PART 2: ZERO-SHOT DOCUMENT CLASSIFICATION (NLI)")
    print("="*60)
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    
    document = "The central bank raised interest rates to control rising inflation."
    candidate_labels = ["Politics", "Economy", "Sports", "Technology"]
    
    classification = classifier(document, candidate_labels)
    print(f"Document: {document}
")
    print("Predicted Class Probabilities:")
    for label, score in zip(classification["labels"], classification["scores"]):
        print(f"  - {label:12s}: {score:.4f}")

if __name__ == "__main__":
    main()
