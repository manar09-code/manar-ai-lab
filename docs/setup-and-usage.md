# Manar AI Lab: Setup and Usage

## 1. Overview

This guide explains how to prepare the project environment, build the RAG assets, configure the API, and run the automated tests.

Manar AI Lab is an experimental portfolio project. Full model inference requires compatible model dependencies, access to model weights, and sufficient system memory. The test suite and several development tasks can run without GPU inference.

## 2. Requirements

- Python 3.10 or later.
- Git.
- A compatible environment with sufficient memory for the selected model configuration.
- Internet access for initial dependency and model downloads, where required.

A CUDA-compatible NVIDIA GPU is useful for model inference and fine-tuning, but is not required for every development task.

## 3. Installation

Clone the repository:

```bash
git clone https://github.com/manar09-code/manar-ai-lab.git
cd manar-ai-lab
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Dependency installation may vary depending on the operating system, Python version, CUDA environment, and available hardware.

## 4. Prepare the RAG Knowledge Base

The RAG subsystem requires document chunks, a FAISS index, and corresponding metadata.

Build the document chunks:

```bash
python rag/data/build_chunks.py
```

Build the embedding index:

```bash
python rag/embeddings/build_index.py
```

The generated assets include:

- `rag/data/chunks.json`
- `rag/embeddings/faiss.index`
- `rag/embeddings/metadata.json`

The embedding model `sentence-transformers/all-MiniLM-L6-v2` may be downloaded on first use.

## 5. Configure the API

Set an API key in the environment. Do not commit real credentials to the repository.

```bash
export MANAR_API_KEY='replace-with-a-local-secret'
```

On Windows PowerShell:

```powershell
$env:MANAR_API_KEY = 'replace-with-a-local-secret'
```

To use an optional PEFT adapter, set `QWEN_ADAPTER_PATH` to a valid adapter directory:

```bash
export QWEN_ADAPTER_PATH='/path/to/adapter'
```

The adapter directory must contain `adapter_config.json` and either `adapter_model.safetensors` or `adapter_model.bin`. If the configured adapter is invalid, initialization fails rather than silently switching to the base model.

## 6. Start the API

Run the FastAPI application with Uvicorn:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The service will be available at `http://127.0.0.1:8000`.

Check basic service health:

```bash
curl http://127.0.0.1:8000/health
```

Check agent readiness:

```bash
curl http://127.0.0.1:8000/ready
```

The `/health` and `/ready` endpoints do not require an API key. The `/warmup`, `/generate`, and `/agent` endpoints require the `X-API-Key` header.

Example agent request:

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: replace-with-a-local-secret' \
  -d '{"question":"What is 12 multiplied by 8?","max_tool_calls":3}'
```

The `/generate` endpoint accepts a direct generation request. The `/agent` endpoint returns the answer together with tool-use information and execution metrics.

Model initialization is lazy. The first generation, agent, or warmup request may take longer because the model must be loaded. These operations require compatible dependencies, model weights, and sufficient memory.

## 7. Run the Automated Tests

Run the complete test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The latest recorded regression run completed with 216 tests passing and zero failures in 3.616 seconds. Results may vary after code or environment changes.

## 8. Related Documentation

- [Project README](../README.md)
- [System Architecture](architecture.md)
- [Demo Guide](demo-guide.md)
- [Experiments](experiments/)
