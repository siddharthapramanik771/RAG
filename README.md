# NotebookLM-Style Self-Hosted Hybrid RAG & Re-ranking Engine

A production-ready, fully containerized, self-hosted Retrieval-Augmented Generation (RAG) system with an interactive React dashboard, powered by **FastAPI**, **Qdrant Vector Database**, **BM25Plus Sparse Search**, **Cross-Encoder Re-ranking**, **Redis Task Queue**, **PostgreSQL**, and **Local Quantized LLMs (Qwen / LLaMA.cpp)**.

Designed to provide a grounded, **NotebookLM-style** generative QA experience: upload documents of any size, index them with sub-second hybrid retrieval, and ask questions with cited sources—all running locally or through hybrid cloud providers.

---

## 🏗️ Architecture Overview

The system is fully containerized via **Docker Compose** across 7 dedicated services:

```
                                  +-----------------------+
                                  |   React Dashboard     |
                                  |   (Port 3000 / Nginx) |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |   FastAPI Backend     |
                                  |   (Port 8000)         |
                                  +-----+-----------+-----+
                                        |           |
            +---------------------------+           +---------------------------+
            |                                                                   |
            v                                                                   v
+-----------------------+                                           +-----------------------+
|  PostgreSQL Database  |                                           |   Redis Task Queue    |
|  (Port 5432)          |                                           |   (Port 6379)         |
|  Task & Doc Metadata  |                                           |   + Redis Commander   |
+-----------------------+                                           |     (Port 8081)       |
                                                                    +-----------+-----------+
                                                                                |
                                                                                v
+-----------------------+                                           +-----------------------+
|  Qdrant Vector DB     | <---------------------------------------- |   Ingestion Worker    |
|  (Port 6333 / 6334)   |                                           |   & Housekeeper       |
|  Dense Embeddings     |                                           |   (Background Daemon) |
+-----------------------+                                           +-----------------------+
            ^                                                                   |
            |                                                                   v
+-----------------------+                                           +-----------------------+
|  Local BM25Plus Index | <-----------------------------------------+   Disk Cache & Models |
|  (data/bm25_indexes)  |                                           |   (data/file_cache)   |
+-----------------------+                                           +-----------------------+
```

### Services Breakdown:
1. **`react-rag-frontend`** (Port 3000): Modern React + Vite dashboard providing Generative QA, Ingestion Studio with live stage tracking, Document Manager, and Maintenance Console.
2. **`fastapi-rag-backend`** (Port 8000): Core API service handling hybrid search, reciprocal rank fusion (RRF), cross-encoder re-ranking, and streaming LLM answer generation.
3. **`fastapi-rag-worker`**: Dedicated background worker that dequeues ingestion jobs, runs text extraction, semantic chunking, Anthropic situational contextualization, embedding, and dual-indexing. Also runs the recurring 5-minute automated housekeeping daemon.
4. **`qdrant-hybrid-rag`** (Port 6333/6334): High-performance vector database storing 384-dimensional dense vectors with cosine similarity and payload keyword indexes.
5. **`redis-rag-queue`** (Port 6379): Redis message broker orchestrating asynchronous document ingestion pipelines.
6. **`redis-rag-commander`** (Port 8081): Web-based Redis GUI inspector for queue telemetry and debugging.
7. **`postgres-rag-db`** (Port 5432): Relational store tracking document metadata, task progress, and audit histories.

---

## ⚡ Core Retrieval & Ingestion Pipeline

### 1. Ingestion Pipeline
1. **Instant Raw File Caching**: Files (`.pdf`, `.txt`, `.md`, `.csv`, `.json`) are uploaded and saved to `data/file_cache/` in milliseconds, immediately returning a task ID and avoiding HTTP gateway timeouts.
2. **Background Text Extraction**: Extracts raw text, metadata, and structural headers with page-level boundary markers.
3. **Semantic Chunking**: Splits text dynamically by tracking embedding cosine distance transitions across consecutive sentences rather than arbitrary token boundaries.
4. **Anthropic Situational Context**: Enriches each isolated chunk with global document situational context summaries (using Anthropic Claude, OpenAI, Ollama, or built-in fast heuristic keyword extraction).
5. **Dual-Indexing**:
   - **Dense Vectors**: Encoded with `BAAI/bge-small-en-v1.5` and upserted into Qdrant in batches of 128.
   - **Sparse Tokens**: Tokenized with stopword filtering and indexed into atomic `BM25Plus` collection files.
6. **Checkpoint Resumption**: Every stage (`parsing`, `chunking`, `contextualizing`, `embedding`, `indexing`) writes an atomic checkpoint to disk. If interrupted, the task resumes directly from its last saved state without re-running previous stages.

### 2. Retrieval & Generative Pipeline
1. **Hybrid Candidate Retrieval**:
   - Retrieves top-$K$ dense vector candidates from Qdrant via Cosine Similarity.
   - Retrieves top-$K$ sparse token candidates from BM25Plus using BM25 scoring.
2. **Rank Fusion**: Fuses dense and sparse rankings using **Reciprocal Rank Fusion (RRF)**:
   $$RRF(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{w_m}{k + r_m(d)}$$
   (where $k=60$ by default, with configurable weights $w_{\text{dense}}$ and $w_{\text{sparse}}$).
3. **Cross-Encoder Re-ranking**: Evaluates fused candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` to compute query-passage cross-attention scores.
4. **Grounded Answer Generation**: Feeds the top re-ranked contextual chunks to the selected LLM provider (Local quantized Qwen, Ollama, Anthropic Claude, or OpenAI) to generate structured, NotebookLM-style answers with cited source passages.

---

## 🚀 Getting Started

### Prerequisites
- [Docker](https://docs.docker.com/get-docker/) & [Docker Compose](https://docs.docker.com/compose/)
- Minimum 4 GB RAM available for containers (8 GB recommended if running local LLM)

### 1. Clone & Configure
```bash
git clone https://github.com/siddharthapramanik771/RAG.git
cd RAG
```

Create a `.env` file in the project root:
```env
# Optional: HuggingFace Token (accelerates initial model downloads)
HF_TOKEN=

# Optional: Cloud LLM Keys (if not using local CPU model)
ANTHROPIC_API_KEY=
OPENAI_API_KEY=

# Local LLM Configuration (Pre-configured CPU-optimized Qwen 1.5B Instruct)
LOCAL_LLM_REPO=Qwen/Qwen2.5-1.5B-Instruct-GGUF
LOCAL_LLM_FILE=qwen2.5-1.5b-instruct-q4_k_m.gguf
LOCAL_LLM_CHAT_FORMAT=chatml

# Ollama Integration (Optional local model endpoint)
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=gemma3:1b
```

### 2. Launch the Application Stack
```bash
docker compose up -d --build
```

On first run, the embedding model (`bge-small-en-v1.5`), cross-encoder (`ms-marco-MiniLM-L-6-v2`), and local quantized LLM are downloaded and cached permanently to `./data/models/`. Subsequent boots take less than 5 seconds.

### 3. Access Dashboards
| Service | URL | Description |
|---|---|---|
| **Frontend Web Dashboard** | [http://localhost:3000](http://localhost:3000) | Full NotebookLM-style interactive UI |
| **FastAPI Swagger API** | [http://localhost:8000/docs](http://localhost:8000/docs) | Interactive OpenAPI documentation |
| **Qdrant Vector Studio** | [http://localhost:6333/dashboard](http://localhost:6333/dashboard) | Vector collection inspector |
| **Redis Commander** | [http://localhost:8081](http://localhost:8081) | Redis queue and state telemetry |

---

## 🧠 Models & Hardware Optimization

| Component | Default Model | Specs / Device |
|---|---|---|
| **Dense Embedder** | `BAAI/bge-small-en-v1.5` | 384 dimensions, normalized cosine, CPU/CUDA |
| **Cross-Encoder** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Sentence-Transformers cross-attention, CPU/CUDA |
| **Sparse Engine** | `BM25Plus` | Okapi BM25 with lower-bound tuning, local atomic JSON |
| **Local LLM** | `Qwen2.5-1.5B-Instruct-GGUF` | 4-bit quantized (q4_k_m), multi-threaded CPU (`llama-cpp-python`) |
| **External Providers** | Anthropic Claude, OpenAI, Ollama | Configurable per query via UI or API |

---

## 🛠️ Dashboard Features

1. **Hybrid Search & Analysis**:
   - Visualizes Dense rank/scores, BM25 rank/scores, RRF fusion scores, and Cross-Encoder confidence.
   - Inspect situational context summaries and chunk metadata.
2. **Generative QA ("Ask AI")**:
   - Natural language query answering grounded strictly on indexed documents.
   - Source cards displaying exact passage snippets, document titles, and similarity scores.
3. **Ingestion & Chunking Studio**:
   - 2-step pipeline with instant file upload and background Redis queue execution.
   - Real-time 6-stage progress tracker (`Cached` &rarr; `Text Parsing` &rarr; `Semantic Chunking` &rarr; `Situational Context` &rarr; `Vector Embedding` &rarr; `Dual Indexing`).
   - Sample chunk inspection showing Anthropic situational context summaries.
   - Queue telemetry showing waiting, in-flight, and completed jobs.
4. **Document Manager**:
   - Browse documents by collection.
   - View chunk count, metadata, and creation timestamps.
   - Single-click document deletion that removes all associated chunks from both Qdrant and BM25.
5. **Cross-Encoder Playground**:
   - Test and compare query-passage relevance scores directly with the Cross-Encoder.
6. **Collections & Maintenance Console**:
   - Live metrics for vector points, dimensions, distance metrics, and BM25 index counts.
   - **System Self-Healing & Housekeeper** controls.

---

## 🧹 Automated Self-Healing & Housekeeping

The engine includes a background self-healing housekeeper that runs **every 5 minutes** and on-demand via the Web UI / REST API:

1. **Auto-Retry Failed Tasks from Checkpoints**:
   - Detects tasks that failed due to transient issues (timeouts, container restarts, connection drops).
   - Resumes them automatically from their last saved stage checkpoint without repeating completed work.
2. **Cache Pruning & Disk Reclamation**:
   - Removes raw cached files (`task_xyz_file.pdf`) once their tasks reach `completed`.
   - Prunes abandoned `.tmp` / `.part` upload artifacts and orphaned checkpoints older than 24 hours while safely preserving active and retryable checkpoints.
3. **Data Integrity Reconciliation**:
   - Detects stalled `processing` tasks (inactivity > 10 min) and transitions them to `failed` with checkpoints preserved for safe retry.
   - Cleans phantom task IDs from Redis queue sets (`rag:queue:processing`).
   - Verifies Qdrant point counts against BM25 index document counts; if out of sync, automatically scrolls points from Qdrant and rebuilds the BM25 index.
   - Enforces required Qdrant payload keyword indexes (`doc_id`).

---

## 📡 REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | `GET` | Subsystem connectivity, loaded models, and queue stats |
| `/api/v1/upload` | `POST` | Upload and cache file, queueing background ingestion job |
| `/api/v1/tasks/{task_id}` | `GET` | Get real-time status, stage, and progress of an ingestion task |
| `/api/v1/tasks` | `GET` | List active and historical ingestion tasks |
| `/api/v1/tasks/{task_id}` | `DELETE` | Dismiss task and delete its cached file |
| `/api/v1/tasks/{task_id}/retry` | `POST` | Resume an individual failed task from its last checkpoint |
| `/api/v1/system/housekeep` | `POST` | Run immediate full housekeeping cycle and return report |
| `/api/v1/system/housekeep/status`| `GET` | Get status and report of the latest housekeeping cycle |
| `/api/v1/search` | `POST` | Hybrid dense/sparse search with RRF and cross-encoder re-ranking |
| `/api/v1/ask` | `POST` | Generative QA using hybrid retrieval and selected LLM |
| `/api/v1/collections` | `GET` | List all collections with Qdrant points and BM25 doc counts |
| `/api/v1/collections/{name}` | `DELETE` | Delete collection and its synchronized BM25 index |
| `/api/v1/collections/{name}/documents` | `GET` | List aggregated documents and chunk counts in a collection |
| `/api/v1/collections/{name}/documents/{doc_id}` | `DELETE` | Delete document and its chunks from Qdrant and BM25 |
| `/api/v1/rerank` | `POST` | Cross-encoder passage scoring playground |
| `/api/v1/queue` | `GET` | Real-time Redis queue state and metrics |

---

## 💾 Storage & Data Persistence

All data is stored across named Docker volumes and local directory mounts:

- **PostgreSQL Database**: `pg_data` volume
- **Qdrant Vector Storage**: `qdrant_storage` volume
- **Redis Queue Data**: `redis_data` volume
- **Model Cache**: `./data/models` (mounted to `/app/data/models`)
- **BM25 Indices**: `./data/bm25_indexes` (mounted to `/app/data/bm25_indexes`)
- **File Cache & Checkpoints**: `./data/file_cache` (mounted to `/app/data/file_cache`)

### Resetting All Data
To wipe all indexed data, vector collections, and reset the database:
```bash
docker compose down -v
rm -rf ./data/bm25_indexes/* ./data/file_cache/*
```
*(Model weights in `./data/models/` can be kept to avoid re-downloading).*

### 2. Launch the Application Stack
```bash
docker compose up -d --build
```

On first run, the embedding model (`bge-small-en-v1.5`), cross-encoder (`ms-marco-MiniLM-L-6-v2`), and local quantized LLM are downloaded and cached permanently to `./data/models/`. Subsequent boots take less than 5 seconds.

### 3. Access Dashboards
| Service | URL | Description |
|---|---|---|
| **Frontend Web Dashboard** | [http://localhost:3000](http://localhost:3000) | Full NotebookLM-style interactive UI |
| **FastAPI Swagger API** | [http://localhost:8000/docs](http://localhost:8000/docs) | Interactive OpenAPI documentation |
| **Qdrant Vector Studio** | [http://localhost:6333/dashboard](http://localhost:6333/dashboard) | Vector collection inspector |
| **Redis Commander** | [http://localhost:8081](http://localhost:8081) | Redis queue and state telemetry |

---

## 🧠 Models & Hardware Optimization

| Component | Default Model | Specs / Device |
|---|---|---|
| **Dense Embedder** | `BAAI/bge-small-en-v1.5` | 384 dimensions, normalized cosine, CPU/CUDA |
| **Cross-Encoder** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Sentence-Transformers cross-attention, CPU/CUDA |
| **Sparse Engine** | `BM25Plus` | Okapi BM25 with lower-bound tuning, local atomic JSON |
| **Local LLM** | `Qwen2.5-1.5B-Instruct-GGUF` | 4-bit quantized (q4_k_m), multi-threaded CPU (`llama-cpp-python`) |
| **External Providers** | Anthropic Claude, OpenAI, Ollama | Configurable per query via UI or API |

---

## 🛠️ Dashboard Features

1. **Hybrid Search & Analysis**:
   - Visualizes Dense rank/scores, BM25 rank/scores, RRF fusion scores, and Cross-Encoder confidence.
   - Inspect situational context summaries and chunk metadata.
2. **Generative QA ("Ask AI")**:
   - Natural language query answering grounded strictly on indexed documents.
   - Source cards displaying exact passage snippets, document titles, and similarity scores.
3. **Ingestion & Chunking Studio**:
   - 2-step pipeline with instant file upload and background Redis queue execution.
   - Real-time 6-stage progress tracker (`Cached` &rarr; `Text Parsing` &rarr; `Semantic Chunking` &rarr; `Situational Context` &rarr; `Vector Embedding` &rarr; `Dual Indexing`).
   - Sample chunk inspection showing Anthropic situational context summaries.
   - Queue telemetry showing waiting, in-flight, and completed jobs.
4. **Document Manager**:
   - Browse documents by collection.
   - View chunk count, metadata, and creation timestamps.
   - Single-click document deletion that removes all associated chunks from both Qdrant and BM25.
5. **Cross-Encoder Playground**:
   - Test and compare query-passage relevance scores directly with the Cross-Encoder.
6. **Collections & Maintenance Console**:
   - Live metrics for vector points, dimensions, distance metrics, and BM25 index counts.
   - **System Self-Healing & Housekeeper** controls.

---

## 🧹 Automated Self-Healing & Housekeeping

The engine includes a background self-healing housekeeper that runs **every 5 minutes** and on-demand via the Web UI / REST API:

1. **Auto-Retry Failed Tasks from Checkpoints**:
   - Detects tasks that failed due to transient issues (timeouts, container restarts, connection drops).
   - Resumes them automatically from their last saved stage checkpoint without repeating completed work.
2. **Cache Pruning & Disk Reclamation**:
   - Removes raw cached files (`task_xyz_file.pdf`) once their tasks reach `completed`.
   - Prunes abandoned `.tmp` / `.part` upload artifacts and orphaned checkpoints older than 24 hours while safely preserving active and retryable checkpoints.
3. **Data Integrity Reconciliation**:
   - Detects stalled `processing` tasks (inactivity > 10 min) and transitions them to `failed` with checkpoints preserved for safe retry.
   - Cleans phantom task IDs from Redis queue sets (`rag:queue:processing`).
   - Verifies Qdrant point counts against BM25 index document counts; if out of sync, automatically scrolls points from Qdrant and rebuilds the BM25 index.
   - Enforces required Qdrant payload keyword indexes (`doc_id`).

---

## 📡 REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | `GET` | Subsystem connectivity, loaded models, and queue stats |
| `/api/v1/upload` | `POST` | Upload and cache file, queueing background ingestion job |
| `/api/v1/tasks/{task_id}` | `GET` | Get real-time status, stage, and progress of an ingestion task |
| `/api/v1/tasks` | `GET` | List active and historical ingestion tasks |
| `/api/v1/tasks/{task_id}` | `DELETE` | Dismiss task and delete its cached file |
| `/api/v1/tasks/{task_id}/retry` | `POST` | Resume an individual failed task from its last checkpoint |
| `/api/v1/system/housekeep` | `POST` | Run immediate full housekeeping cycle and return report |
| `/api/v1/system/housekeep/status`| `GET` | Get status and report of the latest housekeeping cycle |
| `/api/v1/search` | `POST` | Hybrid dense/sparse search with RRF and cross-encoder re-ranking |
| `/api/v1/ask` | `POST` | Generative QA using hybrid retrieval and selected LLM |
| `/api/v1/collections` | `GET` | List all collections with Qdrant points and BM25 doc counts |
| `/api/v1/collections/{name}` | `DELETE` | Delete collection and its synchronized BM25 index |
| `/api/v1/collections/{name}/documents` | `GET` | List aggregated documents and chunk counts in a collection |
| `/api/v1/collections/{name}/documents/{doc_id}` | `DELETE` | Delete document and its chunks from Qdrant and BM25 |
| `/api/v1/rerank` | `POST` | Cross-encoder passage scoring playground |
| `/api/v1/queue` | `GET` | Real-time Redis queue state and metrics |

---

## 💾 Storage & Data Persistence

All data is stored across named Docker volumes and local directory mounts:

- **PostgreSQL Database**: `pg_data` volume
- **Qdrant Vector Storage**: `qdrant_storage` volume
- **Redis Queue Data**: `redis_data` volume
- **Model Cache**: `./data/models` (mounted to `/app/data/models`)
- **BM25 Indices**: `./data/bm25_indexes` (mounted to `/app/data/bm25_indexes`)
- **File Cache & Checkpoints**: `./data/file_cache` (mounted to `/app/data/file_cache`)

### Resetting All Data
To wipe all indexed data, vector collections, and reset the database:
```bash
docker compose down -v
rm -rf ./data/bm25_indexes/* ./data/file_cache/*
```
*(Model weights in `./data/models/` can be kept to avoid re-downloading).*

