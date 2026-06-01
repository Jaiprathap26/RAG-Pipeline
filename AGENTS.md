# AGENTS.md — RAG-Pipeline

## Project Purpose
This project implements a production-grade Retrieval-Augmented Generation (RAG) pipeline.
It ingests documents from Google Cloud Storage, processes them using both fixed and semantic chunking strategies,
stores embeddings in a vector database, and provides an evaluation dashboard with context recall and faithfulness metrics.

---

## Tech Stack
- **Language:** Python 3.11+
- **Document Storage:** Google Cloud Storage
- **Chunking:** Fixed-size chunking + Semantic chunking (using sentence embeddings)
- **Embeddings:** Google Gemini Embeddings API
- **Vector Store:** PostgreSQL + pgvector (or ChromaDB for local dev)
- **LLM:** Google Gemini API
- **Evaluation:** RAGAS framework (context recall, faithfulness, answer relevancy)
- **Dashboard:** Streamlit
- **Deployment:** Google Cloud Run

---

## Build Instructions

### Prerequisites
- Python 3.11+
- Google Cloud project with Cloud Storage and Gemini API enabled
- PostgreSQL with pgvector OR ChromaDB installed

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Environment Variables
Create a `.env` file:
```
GEMINI_API_KEY=your_gemini_api_key
GCS_BUCKET_NAME=your_bucket_name
DATABASE_URL=postgresql://user:password@host:5432/rag_db
```

### Run Locally
```bash
streamlit run dashboard.py
```

### Run Ingestion Pipeline
```bash
python ingest.py --source gcs --bucket your_bucket_name
```

### Run with Docker
```bash
docker build -t rag-pipeline .
docker run -p 8501:8501 rag-pipeline
```

---

## Coding Standards
- Follow PEP 8 style guide
- All classes and functions must have docstrings
- Use type hints on all function signatures
- Chunking strategies must be implemented as interchangeable classes with a common interface
- All GCS and database calls must handle exceptions gracefully with retries
- Use `logging` module; log at INFO level for pipeline steps, DEBUG for chunk details
- Never hardcode credentials; use environment variables or Secret Manager

---

## Project Structure
```
RAG-Pipeline/
├── dashboard.py            # Streamlit evaluation dashboard
├── ingest.py               # CLI ingestion entry point
├── pipeline/
│   ├── loader.py           # GCS document loader
│   ├── chunkers/
│   │   ├── fixed_chunker.py    # Fixed-size chunking
│   │   └── semantic_chunker.py # Semantic chunking
│   ├── embedder.py         # Gemini embedding wrapper
│   └── retriever.py        # Vector store retrieval
├── evaluation/
│   ├── evaluator.py        # RAGAS evaluation runner
│   └── metrics.py          # Context recall + faithfulness metrics
├── tests/
│   ├── test_chunkers.py
│   ├── test_retriever.py
│   └── test_evaluator.py
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

---

## Testing Commands
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=term-missing

# Test chunkers specifically
pytest tests/test_chunkers.py -v
```

---

## Deployment Expectations
- Deploy to **Google Cloud Run**
- Container must listen on port **8501**
- All secrets injected via Cloud Run environment variables
- Pipeline must handle documents up to **50MB**
- Evaluation dashboard must load within **10 seconds**

---

## Key Features to Implement
1. **GCS Loader** — Download and parse PDF/TXT documents from Cloud Storage
2. **Fixed Chunker** — Split documents into fixed-size chunks (512 tokens, 50-token overlap)
3. **Semantic Chunker** — Split documents at natural semantic boundaries using embedding similarity
4. **Evaluation Dashboard** — Display side-by-side comparison of fixed vs. semantic chunking with RAGAS metrics
5. **Context Recall Metric** — Measure how much of the ground truth is covered by retrieved context
6. **Faithfulness Metric** — Measure whether generated answer is grounded in retrieved context
