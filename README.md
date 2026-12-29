# Manar AI Lab

A personal AI assistant prototype combining Qwen3 inference, retrieval-augmented generation (RAG), tool-using agents, persistent conversations, and a FastAPI backend with a Streamlit interface.

**Status:** Experimental portfolio project. Local CPU inference, retrieval, API behavior, and automated tests have been evaluated. Public production deployment and GPU inference are not currently validated.

## Overview

Manar AI Lab explores how an open-weight language model can work with a private knowledge base and external tools to produce source-grounded responses.

The project includes:

- **LLM inference:** Qwen3 integration using PyTorch and Hugging Face Transformers.
- **RAG pipeline:** Document ingestion, text chunking, sentence-transformer embeddings, FAISS retrieval, and source-aware evidence.
- **Agent orchestration:** Tool selection and execution, including knowledge-base retrieval and calculator operations.
- **Evidence handling:** Source and page metadata preservation, citation validation, and insufficient-evidence handling.
- **REST API:** FastAPI endpoints with API-key authentication, health checks, readiness management, and model warm-up.
- **Conversation management:** Persistent conversation history.
- **User interface:** Streamlit chat interface connected to the FastAPI backend.
- **Evaluation:** Automated tests and source-grounded generation and retrieval benchmarks.

## Architecture

```text
                 Streamlit UI
                      |
                      v
                 FastAPI API
              API-key authentication
                      |
                      v
                 Qwen Agent
                      |
          +-----------+-----------+
          |                       |
          v                       v
      RAG Search              Calculator
          |
          v
    FAISS Vector Index
          |
          v
 Sentence Transformer
          |
          v
   Source Documents
```

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Language model | Qwen3 |
| Inference | PyTorch, Transformers |
| Embeddings | Sentence Transformers |
| Vector retrieval | FAISS |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| HTTP client | HTTPX |
| Evaluation | Python unittest, custom evaluation scripts |
| Engineering | Git, GitHub |

## Model Configuration

The project supports configurable Qwen3 model selection.

The agent uses `QWEN_MODEL_NAME`, while the standalone generator uses `MANAR_QWEN_MODEL`.

Both source-code defaults currently point to `Qwen/Qwen3-8B`.

For local evaluation, Qwen3-0.6B was used through a local Hugging Face model cache. The benchmark results below therefore describe that tested configuration, not an 8B model evaluation.

Example configuration:

```env
MANAR_API_KEY=replace_with_a_local_secret
MANAR_API_URL=http://127.0.0.1:8000

QWEN_MODEL_NAME=Qwen/Qwen3-0.6B
MANAR_QWEN_MODEL=Qwen/Qwen3-0.6B
```

Use a model and hardware configuration appropriate to your available memory. Model weights are not included in this repository.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/manar09-code/manar-ai-lab.git
cd manar-ai-lab
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and configure your local API key and model settings.

Never commit `.env` or real credentials.

### 5. Prepare the RAG knowledge base

```bash
python rag/data/build_chunks.py
python rag/embeddings/build_index.py
```

These commands generate the chunks, FAISS index, and metadata used by retrieval. Generated assets and model weights are excluded from Git.

### 6. Start the API

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API uses `MANAR_API_KEY` for protected endpoints.

### 7. Start the Streamlit interface

In a second terminal, activate the virtual environment and run:

```bash
streamlit run app.py
```

The interface connects to the backend using `MANAR_API_URL` and `MANAR_API_KEY`.

## Evaluation

The latest local verification recorded:

### Automated tests

| Result | Value |
|---|---:|
| Tests passed | 286 |
| Subtests passed | 95 |
| Test failures | 0 |

### Generation evaluation

| Metric | Result |
|---|---:|
| Evaluation cases | 22 |
| Cases passed | 22/22 |
| Answerable cases passed | 17/17 |
| Source hit rate | 100% |
| Required-term checks | 100% |
| Citation validity checks | 100% |
| Abstention checks | 100% |

### Retrieval evaluation

| Metric | Result |
|---|---:|
| Expected-source hits | 17/17 |
| Mean Reciprocal Rank (MRR) | 1.000 |
| Insufficient-evidence cases correctly returned empty results | 5/5 |

### Local inference performance

The Qwen3-0.6B CPU evaluation recorded approximately:

- Average generation time: 7.97 seconds
- Throughput: 3.47 tokens/second
- Peak GPU memory: 0 GB

These are results from a small local evaluation set, not a general performance guarantee. Citation checks include automated validation and post-processing; they do not independently establish perfect model-generated citations.

## Limitations

- The benchmark sets are small and do not establish general model accuracy.
- Local CPU evaluation does not validate GPU inference or production performance.
- Citation validity checks do not guarantee that every generated claim is factually supported.
- The default model configuration is Qwen3-8B; the reported local benchmark used Qwen3-0.6B.
- Model weights, generated RAG assets, local caches, and evaluation output files are not stored in Git.
- The Streamlit interface requires a running and correctly configured FastAPI backend.
- Public deployment has not been validated.

## Repository Structure

```text
agents/              Agent runtime, tools, policies, evaluation
api/                 FastAPI application and endpoints
docs/                Architecture, setup, and experiment documentation
rag/                 Document processing, embeddings, retrieval, generation
tests/               Automated tests
ui/                  API client for the Streamlit interface
app.py               Streamlit application
requirements.txt     Python dependencies
.env.example         Environment configuration template
```

## Engineering Principles

- Evaluate behavior using reproducible tests and benchmarks.
- Preserve source metadata and evidence throughout retrieval.
- Treat insufficient evidence as a valid outcome.
- Keep secrets, generated artifacts, and model checkpoints out of Git.
- Report limitations and negative results instead of overstating performance.

## Author

**Manar Degachi**
Software Developer | Final-Year IT Student
GitHub: [manar09-code](https://github.com/manar09-code)

---

This project is developed for learning, experimentation, and portfolio demonstration.
