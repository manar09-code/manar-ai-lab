# Experiment 007: Retrieval-Augmented Generation (RAG)

## Objective

Build a complete RAG pipeline that retrieves relevant information from a small technical knowledge base and uses Qwen3-8B to generate grounded answers.

## Architecture

User Question
-> Embedding Model
-> FAISS Vector Search
-> Relevant Document Chunks
-> Qwen3-8B
-> Grounded Answer + Sources

## Components

| Component | Technology |
|---|---|
| LLM | Qwen/Qwen3-8B |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector store | FAISS IndexFlatIP |
| Documents | Markdown |
| Chunking | 120 words with 25-word overlap |
| Precision | BF16 |
| Generation | Deterministic, do_sample=False |
| GPU | NVIDIA L40S 48 GB |

## Knowledge Base

Three technical documents were used:

- llm_inference.md
- lora_qlora.md
- rag_systems.md

The documents cover LLM inference, LoRA/QLoRA, and RAG.

## Pipeline

Documents are split into smaller chunks. Each chunk is converted into a 384-dimensional embedding using all-MiniLM-L6-v2.

The embeddings are normalized and stored in a FAISS IndexFlatIP vector index.

For each question, the same embedding model converts the question into a vector. FAISS then retrieves the two most similar chunks.

The retrieved chunks are provided to Qwen3-8B as context.

The generation prompt tells Qwen to use only the provided context, avoid unsupported facts, explain when information is missing, and list the source filenames.

Qwen3 thinking mode was disabled with enable_thinking=False so that the generation budget is used for the final answer.

## Evaluation

Four questions were tested.

### Test 1: QLoRA memory usage

Question: How does QLoRA reduce GPU memory usage?

Correct source retrieved: lora_qlora.md.

The answer correctly explained 4-bit NF4 quantization and parameter-efficient fine-tuning.

Result: Pass.

- Generated tokens: 72
- Generation time: 2.44 seconds
- Throughput: 29.52 tokens/sec
- Peak VRAM: 15.45 GB

### Test 2: LLM inference performance

Question: How do you measure LLM inference performance?

Correct source retrieved: llm_inference.md.

The answer correctly identified latency, tokens per second, and GPU memory consumption.

Result: Pass.

- Generated tokens: 32
- Generation time: 0.86 seconds
- Throughput: 37.13 tokens/sec
- Peak VRAM: 15.45 GB

### Test 3: RAG definition

Question: What is Retrieval-Augmented Generation?

Correct source retrieved: rag_systems.md.

The answer correctly described documents, chunks, embeddings, vector search, retrieval, and generation.

Result: Pass.

- Generated tokens: 109
- Generation time: 2.87 seconds
- Throughput: 37.96 tokens/sec
- Peak VRAM: 15.43 GB

### Test 4: Missing information

Question: What optimizer should I use for training a vision transformer?

The knowledge base does not contain information about vision-transformer optimizers.

FAISS still returned the closest available chunks, but Qwen correctly said that the provided context did not contain the required information.

Result: Pass.

- Generated tokens: 36
- Generation time: 0.97 seconds
- Throughput: 37.24 tokens/sec
- Peak VRAM: 15.45 GB

## Results Summary

| Test | Retrieval | Grounded Answer | Missing Information |
|---|---|---|---|
| QLoRA memory | Correct | Yes | N/A |
| Inference performance | Correct | Yes | N/A |
| RAG definition | Correct | Yes | N/A |
| Unknown optimizer | Weak match | Yes | Correctly handled |

## Engineering Observations

The complete RAG pipeline works end-to-end.

It can embed documents, search them with FAISS, provide relevant context to Qwen3-8B, generate grounded answers, identify missing information, show source filenames, and measure generation performance.

A current limitation is that FAISS always returns the closest chunks, even when a question is unrelated to the knowledge base.

A future improvement is to add a similarity threshold so weak matches can be rejected before generation.

The overlapping chunks can also sometimes cause multiple similar chunks from the same document to be retrieved.

## Conclusion

Experiment 007 demonstrates a complete RAG pipeline implemented directly with embeddings, FAISS, and Qwen3-8B without relying on a high-level RAG framework.

The next improvement is retrieval thresholding and more systematic retrieval evaluation.
