# Arivis RAG Pipeline Assistant

A local RAG (Retrieval-Augmented Generation) application that helps you create image analysis pipelines for **arivis Pro** software using natural language.

Describe your analysis goal in plain English → get a recommended pipeline → generate a `.pipeline` XML file you can import directly into arivis Pro. It's purpose is to help newcomers and beginners in image analysis get a quick headstart to arivis Pro via creatinng these image analysis pipelines that can be run in arivis.

Disclaimer: This project is a personal prototype created independently in my own time. It is not affiliated with, endorsed by, or representative of Carl Zeiss AG, its subsidiaries, or any official arivis products or roadmap.

## Prerequisites

1. **Python 3.10+**
2. **Ollama** — local LLM inference engine

## Local Setup

The following directories are **not included** in this repo and must be set up locally:

- `models/` — Download `all-MiniLM-L6-v2` from HuggingFace and place it here
- `dataset/` — Place your arivis operator `.pipeline` files and PDF manual here
- `chroma_db/` — Generated automatically by running `python -m src.ingest`

### Install Ollama

Download and install from [https://ollama.com/download](https://ollama.com/download)

You can use whatever model you want, I used llama3.1:8b and Qwen3:8b. The larger the model, the better the resutls.

```bash
ollama pull llama3.1:8b
```

Verify Ollama is running:

```bash
ollama list
```

You should see `llama3.1:8b` in the list.

## Setup

1. **Create a virtual environment** (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

## Usage

### Start the application

```bash
python src/app.py
```

This launches the Gradio web UI at **http://127.0.0.1:7860**.

### First run — Build the index

1. Click the **Build Index** button in the left panel
2. This parses all operator XMLs, example pipelines, and the arivis Help PDF
3. Embeds them into a local ChromaDB vector store (~2-5 minutes on first run)
4. The index is persisted to `chroma_db/` — subsequent launches skip this step

### Chat workflow

1. **Describe your analysis goal**, e.g.:
   - *"I want to segment cells and count puncta inside each cell"*
   - *"How do I detect neurons and trace their neurites?"*
   - *"I need to track particles over time"*

2. The assistant recommends a pipeline with operator explanations

3. **Confirm** by typing "yes" / "generate" / "ok" to create the `.pipeline` file

4. **Download** the generated file from the left panel and import it into arivis Pro via **Analysis → Import Pipeline**

## Project Structure

```
arivis-rag-llm-v2/
├── dataset/
│   ├── individual-operators/   # 51 operator .pipeline XMLs + descriptions JSON
│   ├── pipelines/              # 18 example multi-operator pipelines
│   └── pdfs/                   # arivis Pro Help manual PDF
├── generated_pipelines/        # Output folder for generated .pipeline files
├── chroma_db/                  # Persisted vector store (auto-created)
├── src/
│   ├── __init__.py
│   ├── ingest.py               # Dataset → LangChain Document parsing
│   ├── vectorstore.py          # ChromaDB build / load / query
│   ├── rag_chain.py            # RAG chain + two-phase conversation logic
│   └── app.py                  # Gradio UI entry point
├── requirements.txt
└── README.md
```

## Configuration

### Change the LLM model

Edit `src/rag_chain.py` and change the `model` parameter in `ArivisChatSession.__init__()`:

```python
session = ArivisChatSession(model="llama3.1:8b")  # default
session = ArivisChatSession(model="qwen2.5-coder:14b")  # alternative
```

Any model available via `ollama list` can be used.

### Change the embedding model

Edit `src/vectorstore.py` and change `EMBEDDING_MODEL`:

```python
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # default (~80 MB, fast)
```

After changing the embedding model, rebuild the index.

## Hardware Requirements

- **GPU**: 6-8 GB VRAM for Llama 3.1 8B (Q4 quantized via Ollama)
- **RAM**: 16 GB recommended
- **Disk**: ~2 GB for model + embeddings + ChromaDB

## Troubleshooting

| Issue | Fix |
|---|---|
| "Ollama connection refused" | Make sure Ollama is running: `ollama serve` |
| "Model not found" | Pull the model: `ollama pull llama3.1:8b` |
| "No index found" | Click **Build Index** in the UI |
| Slow first query | The embedding model downloads on first use (~80 MB) |
| Out of VRAM | Use a smaller model: `ollama pull llama3.2:3b` |
