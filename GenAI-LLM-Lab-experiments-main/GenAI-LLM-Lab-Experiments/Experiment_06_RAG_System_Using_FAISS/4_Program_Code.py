from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

def main():
    # 1. Knowledge Base
    documents = [
        "The Eiffel Tower is located in Paris, France and was completed in 1889.",
        "Retrieval-Augmented Generation combines document retrieval with text generation.",
        "Python is a popular high-level programming language used in AI development.",
        "Vector databases store embeddings and support fast similarity search."
    ]

    print("1. Encoding document corpus into dense embeddings...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = embed_model.encode(documents)

    # 2. Build FAISS Index
    dimension = doc_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(doc_embeddings).astype("float32"))
    print(f"   Indexed {index.ntotal} vectors of dimension {dimension}.")

    # 3. Query & Top-k Retrieval
    query = "What is RAG in AI?"
    print(f"
2. Query: '{query}'")
    query_embedding = embed_model.encode([query]).astype("float32")
    
    k = 2
    distances, indices = index.search(query_embedding, k)
    retrieved_chunks = [documents[i] for i in indices[0]]
    
    print(f"3. Retrieved Top-{k} Context Chunks:")
    for idx, chunk in enumerate(retrieved_chunks, 1):
        print(f"   [{idx}] {chunk}")

    # 4. Context-Augmented Generation
    context = " ".join(retrieved_chunks)
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    
    print("
4. Generating grounded response with FLAN-T5...")
    generator = pipeline("text2text-generation", model="google/flan-t5-base")
    answer = generator(prompt, max_length=60)
    
    print("
" + "="*50)
    print("FINAL GROUNDED ANSWER:")
    print(answer[0]["generated_text"])
    print("="*50)

if __name__ == "__main__":
    main()
