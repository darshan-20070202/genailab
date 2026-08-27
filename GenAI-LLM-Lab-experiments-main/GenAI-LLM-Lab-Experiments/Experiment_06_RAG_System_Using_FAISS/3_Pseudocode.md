# Experiment 6: Pseudocode

```text
START
    IMPORT SentenceTransformer, faiss, numpy, pipeline

    // 1. Corpus definition
    documents = [
        "The Eiffel Tower is located in Paris, France and was completed in 1889.",
        "Retrieval-Augmented Generation combines document retrieval with text generation.",
        "Python is a popular high-level programming language used in AI development.",
        "Vector databases store embeddings and support fast similarity search."
    ]

    // 2. Compute embeddings & build index
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = embed_model.encode(documents)
    index = faiss.IndexFlatL2(dimension=doc_embeddings.shape[1])
    index.add(doc_embeddings)

    // 3. Retrieve top-k
    query = "What is RAG in AI?"
    q_embed = embed_model.encode([query])
    D, I = index.search(q_embed, k=2)
    retrieved = [documents[i] for i in I[0]]

    // 4. Augment & Generate
    context = JOIN(retrieved, " ")
    prompt = "Context: " + context + "
Question: " + query + "
Answer:"
    generator = pipeline("text2text-generation", model="google/flan-t5-base")
    answer = generator(prompt, max_length=60)
    PRINT answer
END
```
