# Manar AI Lab

A personal AI/LLM engineering laboratory focused on building, evaluating, and deploying modern AI systems.

## Objectives

Manar AI Lab is designed to explore and implement:

* Open-weight LLM inference
* LoRA / QLoRA fine-tuning
* Model evaluation and benchmarking
* Retrieval-Augmented Generation (RAG)
* Embeddings and vector databases
* Tool-using AI agents
* Reusable AI APIs
* GPU infrastructure and optimization
* Production-oriented AI deployment

## Architecture

```text
Applications
     │
     ▼
AI API Gateway
     │
     ├── LLM Inference
     ├── RAG
     ├── Agents
     ├── Embeddings
     └── Evaluation
     │
     ▼
GPU Infrastructure
     │
     └── NVIDIA GPU
```

## Development Roadmap

### Phase 1 — LLM Inference

* Deploy an open-weight LLM
* Build an inference service
* Expose a REST API
* Measure latency and token throughput
* Monitor GPU memory usage

### Phase 2 — Fine-Tuning

* Prepare a training dataset
* Implement LoRA / QLoRA fine-tuning
* Compare base and fine-tuned models
* Evaluate model behavior

### Phase 3 — Evaluation

* Create reproducible benchmarks
* Measure latency, throughput, memory usage, and quality
* Document experimental results

### Phase 4 — RAG

* Implement document ingestion
* Generate embeddings
* Add vector search
* Build contextual generation

### Phase 5 — Agents

* Implement tool calling
* Add multi-step reasoning workflows
* Connect agents to real application tools

### Phase 6 — AI Platform

* Build a reusable AI API
* Add authentication and monitoring
* Containerize services
* Prepare deployment infrastructure

### Phase 7 — Application Integration

* Integrate the platform with real applications
* Demonstrate reusable AI infrastructure across projects

## Infrastructure

Initial GPU environment:

* NVIDIA Brev
* NVIDIA L40S 48 GB VRAM
* CUDA
* Python
* Docker
* FastAPI
* Open-source LLM tooling

## Repository Structure

```text
docs/           Architecture, experiments and technical decisions
llm/            LLM inference, fine-tuning and evaluation
rag/            Retrieval-Augmented Generation
agents/         AI agents and tool calling
api/            AI API services
infrastructure/ Deployment and infrastructure configuration
scripts/        Setup and utility scripts
```

## Engineering Principles

* Reproducible experiments
* Measurable performance
* Clear technical documentation
* Modular architecture
* Security by default
* No unnecessary GPU spending
* Source code and configuration tracked in Git
* Large models, datasets and checkpoints kept outside Git
