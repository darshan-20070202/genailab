# Experiment 5: Pseudocode

```text
START
    IMPORT pipeline FROM transformers

    // 1. Sentiment Analysis
    sentiment_analyzer = pipeline("sentiment-analysis")
    reviews = ["The new smartphone has an amazing camera and battery life!", 
               "The delivery was late and the packaging was damaged."]
    FOR review IN reviews:
        res = sentiment_analyzer(review)
        PRINT review, res.label, res.score
    END FOR

    // 2. Zero-Shot Document Classification
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    doc = "The central bank raised interest rates to control rising inflation."
    labels = ["Politics", "Economy", "Sports", "Technology"]
    result = classifier(doc, candidate_labels=labels)
    FOR (label, score) IN result:
        PRINT label, score
    END FOR
END
```
