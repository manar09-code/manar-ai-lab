# Retrieval-Augmented Generation

Retrieval-Augmented Generation, or RAG, combines information retrieval with
language model generation.

A typical RAG pipeline first loads documents and splits them into smaller
chunks. Each chunk is converted into an embedding vector. The vectors are
stored in a vector index so that relevant chunks can be retrieved for a user
query.

At query time, the user question is embedded using the same embedding model.
The vector index searches for semantically similar document chunks. The
retrieved context is then provided to the language model together with the
original question.

RAG can help a language model answer questions using information that was
not included in its original training data.

A useful RAG system should evaluate retrieval quality separately from answer
generation quality. Retrieval metrics can include recall@k and precision@k.

Generation quality can be evaluated using these three criteria:
1. Factual grounding.
2. Relevance.
3. Whether the answer is supported by retrieved context.
