<div align="center">

# ⚡ NotebookLM-Style Hybrid RAG & Re-ranking Engine

### *Production-Ready • Self-Hosted • Dual-Indexed • Cross-Encoder Re-ranked • Self-Healing*

[![CI](https://github.com/siddharthapramanik771/RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/siddharthapramanik771/RAG/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.12.0-DC2626?style=flat&logo=qdrant&logoColor=white)](https://qdrant.tech)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?style=flat&logo=react&logoColor=black)](https://reactjs.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p align="center">
  A high-throughput, self-hosted <strong>Retrieval-Augmented Generation (RAG)</strong> platform featuring a modern <strong>React dashboard</strong>, powered by <strong>FastAPI</strong>, <strong>Qdrant Vector Database</strong>, <strong>BM25Plus Sparse Search</strong>, <strong>Cross-Encoder Re-ranking</strong>, <strong>Anthropic Situational Context</strong>, <strong>Redis Queues</strong>, and <strong>Local Quantized LLMs</strong>.
</p>

[Key Features](#-key-features) • [System Architecture](#-system-architecture) • [Quick Start](#-quick-start) • [Web Studio UI](#-web-studio-ui) • [Self-Healing Housekeeper](#-self-healing--automated-housekeeper) • [API Reference](#-rest-api-reference)

---

</div>

## 🌟 Highlights at a Glance

| Feature | Description | Tech Stack |
|---|---|---|
| **Dual Hybrid Search** | Combines Dense Cosine Similarity with Okapi BM25Plus keyword matching | `bge-small-en-v1.5` + `rank-bm25` |
| **Score Fusion** | Merges dense & sparse candidate rankings with Reciprocal Rank Fusion | RRF ($k=60$) & Relative Score Fusion |
| **Cross-Encoder Re-ranking** | Computes deep query-passage attention to filter hallucinated candidates | `ms-marco-MiniLM-L-6-v2` |
| **Situational Context** | Enriches individual chunks with global document summaries before embedding | Anthropic / OpenAI / Ollama / Heuristic |
| **Instant File Caching** | Absorbs multi-megabyte PDFs in milliseconds with non-blocking task queue | FastAPI + Redis 7 + Disk Cache |
| **Resumable Checkpoints** | Multi-stage pipeline checkpoints progress to disk; zero wasted work on restarts | Checkpoint JSON + SQLite / Postgres |
| **Self-Healing Housekeeper** | Automated 5-min daemon that auto-retries failed tasks, purges cache & heals sync | Background Worker + REST API |
| **Private Local Inference** | Runs quantized LLMs on CPU with zero data leakage to external clouds | `Qwen2.5-1.5B` via `llama-cpp-python` |

---

## 🏗️ System Architecture

The entire stack boots with a single command via **Docker Compose**, orchestrating 7 purpose-built services:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        React Web Dashboard                             │
│                  (Port 3000 • Nginx Reverse Proxy)                     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ HTTP / REST
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                         FastAPI RAG Backend                            │
│                     (Port 8000 • Hybrid Engine)                        │
└───────┬───────────────────────────┬────────────────────────────┬───────┘
        │                           │                            │
        ▼                           ▼                            ▼
┌───────────────┐           ┌───────────────┐            ┌───────────────┐
│  PostgreSQL   │           │  Redis Queue  │            │ Qdrant Vector │
│  (Port 5432)  │           │  (Port 6379)  │            │ (Port 6333)   │
│ Tasks & Docs  │           │ Async Jobs    │            │ 384d Vectors  │
└───────────────┘           └───────┬───────┘            └───────▲───────┘
                                    │                            │
                                    ▼                            │
                    ┌───────────────────────────────┐            │
                    │   Background Worker Daemon    ├────────────┘
                    │   • Semantic Chunking         │
                    │   • Anthropic Context         ├────────────┐
                    │   • Self-Healing Housekeeper  │            │
                    └───────────────┬───────────────┘            │
                                    │                            │
                                    ▼                            ▼
                    ┌───────────────────────────────┐    ┌───────────────┐
                    │    Disk Cache & Checkpoints   │    │ Local BM25    │
                    │      (data/file_cache/)       │    │ Plus Indexes  │
                    └───────────────────────────────┘    └───────────────┘
```

---

## 🔬 How the Pipeline Works

### 1. Ingestion & Dual Indexing Pipeline
```text
Uploaded File (.pdf, .txt, .md, .csv)
  │
  ├─► [Instant Disk Cache] ── Fast HTTP 202 response to UI
  │
  ├─► [Text Extraction] ── PDF & document parser with page markers
  │
  ├─► [Semantic Chunking] ── Cosine distance breakpoints between sentences
  │
  ├─► [Situational Context] ── Anthropic-style document contextual summary
  │
  ├─► [Stage Checkpoint] ── Atomic JSON state saved to disk for safe resumption
  │
  ├─► [Dense Embedding] ── BAAI/bge-small-en-v1.5 (Batch size: 128)
  │      └─► Stored in Qdrant Vector DB
  │
  └─► [Sparse Tokenization] ── Lowercase & stopword filtered BM25Plus
         └─► Stored in local atomic JSON inverted index
```

### 2. Hybrid Retrieval & QA Pipeline
```text
User Question: "What are the deadlock prevention rules?"
  │
  ├─► Dense Vector Search (Qdrant)   ──► Top 15 semantic chunks
  │
  ├─► Sparse Lexical Search (BM25)  ──► Top 15 keyword chunks
  │
  ├─► Reciprocal Rank Fusion (RRF)  ──► Combined candidate pool
  │      Formula: Score = Σ [ W / (60 + Rank) ]
  │
  ├─► Cross-Encoder Re-Ranking      ──► Cross-attention relevance scoring
  │      Model: ms-marco-MiniLM-L-6-v2
  │
  └─► Grounded Generative QA        ──► Top 5 re-ranked contexts fed to LLM
         Providers: Local Qwen 1.5B (CPU) / Ollama / Claude / GPT-4
```

---

## 🚀 Quick Start

### 1. Prerequisites
- [Docker & Docker Compose](https://www.docker.com/products/docker-desktop/) (v20.10+)
- 4 GB+ RAM free (8 GB recommended for local LLM inference)

### 2. Clone and Configure
```bash
git clone https://github.com/siddharthapramanik771/RAG.git
cd RAG
```

*(Optional)* Create a `.env` file to customize API keys or local models:
```env
# Optional: Speeds up model downloads from HuggingFace
HF_TOKEN=

# Optional: Cloud LLMs (if not using local CPU model)
ANTHROPIC_API_KEY=
OPENAI_API_KEY=

# Local LLM (Pre-configured Qwen 2.5 1.5B Instruct GGUF)
LOCAL_LLM_REPO=Qwen/Qwen2.5-1.5B-Instruct-GGUF
LOCAL_LLM_FILE=qwen2.5-1.5b-instruct-q4_k_m.gguf

# Ollama Endpoint (Optional)
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=gemma3:1b
```

### 3. Launch Services
```bash
docker compose up -d --build
```

### 4. Interactive Dashboards
Once running, open your browser:
- 💻 **Frontend Web App**: [http://localhost:3000](http://localhost:3000)
- 📚 **FastAPI Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- 🎯 **Qdrant Vector Dashboard**: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)
- 📊 **Redis Commander GUI**: [http://localhost:8081](http://localhost:8081)

---

## 💻 Web Studio UI

The React dashboard provides a full-featured workspace organized into dedicated studios:

| Studio Tab | Functionality |
|---|---|
| **🔍 Hybrid Search & Analysis** | Execute searches across dense and sparse indexes with side-by-side RRF scoring, Cross-Encoder confidence ratings, and chunk previews. |
| **💬 Ask AI (NotebookLM Mode)** | Ask natural-language questions and receive grounded, hallucination-free answers citing exact document passages and similarity ranks. |
| **📥 Ingestion & Chunking Studio** | Drag-and-drop document upload with real-time 6-stage telemetry progress bar (`Cached` &rarr; `Parsing` &rarr; `Chunking` &rarr; `Contextualizing` &rarr; `Embedding` &rarr; `Dual Indexing`). |
| **📁 Document Manager** | Inspect all documents in a collection, view chunk distributions, and perform atomic deletes that clean both Qdrant and BM25 simultaneously. |
| **🎛️ Cross-Encoder Playground** | Compare how the cross-encoder ranks candidate passages against queries in real-time. |
| **📊 Collections & Maintenance** | Real-time cluster metrics, point counts, vector dimensions, and the **Automated Self-Healing Housekeeper** console. |

---

## 🧹 Self-Healing & Automated Housekeeper

Production RAG systems suffer from container reboots, sudden timeouts, disk saturation, and out-of-sync indexes. This engine includes a dedicated **Housekeeper Service** that runs automatically **every 5 minutes** and on-demand via the UI:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        Housekeeper Service                             │
└──────────────┬─────────────────────────┬───────────────────────┬───────┘
               │                         │                       │
               ▼                         ▼                       ▼
    [1. Auto-Retry Failures]   [2. Prune Stale Cache]   [3. Reconcile Sync]
    • Scans failed tasks       • Deletes raw files of   • Heals stalled jobs
    • Validates checkpoints      completed tasks        • Purges phantom IDs
    • Resumes from last stage  • Removes orphans >24h   • Syncs Qdrant <-> BM25
    • Max 3 auto-retries       • Frees disk space (MB)  • Enforces payload idx
```

- **Checkpoint Resumption**: If a task fails or the container restarts during embedding, the housekeeper resumes directly at the embedding stage without re-parsing or re-chunking.
- **Cache Pruning**: Automatically deletes cached PDFs once successfully indexed, preventing disk saturation.
- **Index Reconciliation**: If Qdrant points count diverges from BM25 count, the housekeeper scrolls Qdrant payloads and reconstructs the BM25 index on the fly.

---

## 📡 REST API Reference

### Ingestion & Background Tasks
- `POST /api/v1/upload`: Upload file (`.pdf`, `.txt`, `.md`, `.csv`, `.json`), cache to disk, and queue background job.
- `GET /api/v1/tasks/{task_id}`: Real-time progress, stage message, and sample chunks.
- `GET /api/v1/tasks`: List all recent and active ingestion tasks.
- `POST /api/v1/tasks/{task_id}/retry`: Manually resume a failed task from its checkpoint.
- `DELETE /api/v1/tasks/{task_id}`: Cancel/dismiss task and purge its cached files.

### Search & Generative QA
- `POST /api/v1/search`: Hybrid search with BM25 + Dense + RRF + Cross-Encoder re-ranking.
- `POST /api/v1/ask`: Generative QA synthesizing an answer from top re-ranked chunks.
- `POST /api/v1/rerank`: Direct cross-encoder query-passage relevance scoring.

### System Maintenance & Collections
- `POST /api/v1/system/housekeep`: Trigger an immediate maintenance & self-healing cycle.
- `GET /api/v1/system/housekeep/status`: View latest maintenance report and metrics.
- `GET /api/v1/collections`: List collections, vector dimensions, and BM25 document counts.
- `DELETE /api/v1/collections/{name}`: Atomically wipe a collection from both Qdrant and BM25.
- `GET /api/v1/collections/{name}/documents`: List aggregated document registry and chunk counts.
- `DELETE /api/v1/collections/{name}/documents/{doc_id}`: Remove a single document and its chunks.
- `GET /api/v1/health`: Cluster health, loaded models, devices (CPU/CUDA), and queue backend.

---

## 🧪 Automated CI & Code Quality

Automated testing and quality checks run on every push and pull request via [GitHub Actions](.github/workflows/ci.yml):

```text
CI / Code Quality & Syntax
  ├── 🐍 Python Syntax, Types & Tests
  │     ├── python -m py_compile (Syntax validation)
  │     ├── ruff check (Syntax & fatal error linting)
  │     ├── pyright (Static type checking on all app services)
  │     └── pytest (Automated unit tests)
  ├── ⚛️ Frontend Build & Syntax Validation
  │     ├── npm ci (Clean dependency installation)
  │     └── npm run build (Vite production bundle verification)
  └── 🐳 Docker Compose Specification Check
        └── docker compose config --quiet (Config validation)
```

To run checks locally:
```bash
# Python Syntax & Unit Tests
python -m py_compile $(git ls-files "*.py")
pytest tests/

# Type Checking
npx pyright app/services app/worker.py app/main.py app/api/v1/endpoints.py

# Frontend Build
cd frontend && npm run build
```

---

## 💾 Data Persistence & Reset

All state is preserved in Docker volumes and local directories:
- **Vector DB Points**: `qdrant_storage` (Docker Volume)
- **Document Metadata**: `pg_data` (Docker Volume)
- **Task Queues**: `redis_data` (Docker Volume)
- **Downloaded Models**: `./data/models/` (Local Host Bind)
- **BM25 Inverted Indexes**: `./data/bm25_indexes/` (Local Host Bind)
- **File Cache & Checkpoints**: `./data/file_cache/` (Local Host Bind)

To completely reset the system:
```bash
docker compose down -v
rm -rf ./data/bm25_indexes/* ./data/file_cache/*
```
*(Downloaded model weights in `./data/models/` are preserved).*

---

<div align="center">
  <sub>Built with ❤️ for privacy-preserving, production-grade AI Search.</sub>
</div>

<div align="center">
  <sub>Built with ❤️ for privacy-preserving, production-grade AI Search.</sub>
</div>

