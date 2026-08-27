# Experiment 6: Algorithm and Procedure

## Algorithm
1. **Document Corpus Preparation**: Define a list of domain knowledge document passages.
2. **Dense Vector Embedding**: Load `SentenceTransformer("all-MiniLM-L6-v2")` and compute embeddings for all documents.
3. **FAISS Index Construction**:
   - Determine embedding vector dimension $d$.
   - Instantiate `faiss.IndexFlatL2(d)` and add document embedding vectors.
4. **Query Embedding & Search**:
   - Embed the incoming user query.
   - Execute `index.search(query_vec, k=2)` to retrieve indices and distance scores of the top-2 nearest chunks.
5. **Prompt Augmentation**: Assemble the augmented context string:
   `"Context: <retrieved_chunks>
Question: <query>
Answer:"`
6. **Answer Generation**: Pass augmented prompt to `google/flan-t5-base` and display grounded output.
