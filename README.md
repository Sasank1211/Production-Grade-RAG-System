# Production-Grade Retrieval-Augmented Generation (RAG) System

## Project Overview

This project implements a Production-Grade Retrieval-Augmented Generation (RAG) system designed to improve document retrieval accuracy and answer quality using advanced retrieval and evaluation techniques.

## Project Architecture

The project is implemented in three phases.

### Phase 1: Basic RAG Implementation
- PDF document loading using LangChain.
- Document splitting and chunking.
- Text embeddings using HuggingFace.
- Vector storage using ChromaDB.
- Semantic similarity search.
- Answer generation using Ollama and Gemma 3.

### Phase 2: Advanced Retrieval
- BM25 keyword-based retrieval.
- Vector similarity search.
- Hybrid retrieval combining BM25 and vector search.
- Reciprocal Rank Fusion (RRF).
- Duplicate result handling.

### Phase 3: Reranking and Evaluation
- CrossEncoder reranking using Sentence Transformers.
- Cohere Rerank integration.
- Faithfulness evaluation.
- Answer relevancy.
- Context precision.
- Context recall.
- RAGAS evaluation framework.

## Technology Stack

- Python
- LangChain
- ChromaDB
- HuggingFace Embeddings
- BM25
- Sentence Transformers
- Cohere Rerank
- Ollama
- Gemma 3
- RAGAS

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/Production-Grade-RAG-System.git
   ```

2. Navigate into the project:

   ```bash
   cd Production-Grade-RAG-System
   ```

3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate the environment on Windows:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Install and start Ollama, then pull Gemma 3:

   ```bash
   ollama pull gemma3:4b
   ```

7. Add your PDF documents to the documents directory.

8. Configure API keys in a local `.env` file if using Cohere.

## Running the Project

Run RAG evaluation:

```bash
python evaluate_rag.py
```

## Evaluation Metrics

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

## Project Objective

The objective is to move from a basic RAG demonstration to a production-oriented system by improving retrieval quality, optimizing document relevance through reranking, and measuring answer quality using evaluation metrics.

## Future Improvements

- FastAPI integration.
- Incremental document ingestion.
- Metadata filtering.
- Retrieval performance monitoring.
- Production deployment.
