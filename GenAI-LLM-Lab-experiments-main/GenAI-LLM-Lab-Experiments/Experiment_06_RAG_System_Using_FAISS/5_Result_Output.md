# Experiment 6: Result and Output

## Sample Terminal Output
```text
1. Encoding document corpus into dense embeddings...
   Indexed 4 vectors of dimension 384.

2. Query: 'What is RAG in AI?'
3. Retrieved Top-2 Context Chunks:
   [1] Retrieval-Augmented Generation combines document retrieval with text generation.
   [2] Vector databases store embeddings and support fast similarity search.

4. Generating grounded response with FLAN-T5...

==================================================
FINAL GROUNDED ANSWER:
RAG combines document retrieval with text generation using vector databases.
==================================================
```

## Result
A complete RAG pipeline was implemented using FAISS and FLAN-T5, demonstrating grounded contextual question answering without hallucination.
