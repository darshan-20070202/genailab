# Experiment 6: Retrieval-Augmented Generation (RAG) System

## Aim
To build a Retrieval-Augmented Generation (RAG) system utilizing sentence embeddings, a FAISS vector index, and a generative language model to produce grounded answers.

## Objectives
- Generate dense vector representations using `sentence-transformers/all-MiniLM-L6-v2`.
- Construct and query an exact L2 distance FAISS vector index (`IndexFlatL2`).
- Augment prompt context with top-$k$ retrieved chunks to eliminate hallucinations using `google/flan-t5-base`.

## Software Requirements
- Python 3.9+
- `sentence-transformers`, `faiss-cpu`, `transformers`, `numpy`
