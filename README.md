<div align="center">

# 🤖 AI Knowledge Assistant & Executive ETL Suite

**Auditable RAG with Citations, Cost Tracking & Accuracy Eval · Automated Multi-Source ETL, Async Scraping & Executive PDF Reporting**

*FastAPI · Qdrant & pgvector · Async SSE Streaming · Automated Hallucination Eval · Pydantic v2 · HTTPX Retries · DuckDB · ReportLab PDF*

<p>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Qdrant%20%26%20pgvector-Vector%20DB-DC244C?style=for-the-badge" alt="Vector DB" />
  <img src="https://img.shields.io/badge/DuckDB-SQL%20ETL-FFF000?style=for-the-badge&logo=duckdb&logoColor=black" alt="DuckDB" />
  <img src="https://img.shields.io/badge/Pydantic%20v2-Validated-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic" />
  <img src="https://img.shields.io/badge/Ruff-Clean%20Lint-261230?style=for-the-badge&logo=ruff&logoColor=white" alt="Ruff" />
</p>

[Architecture](#-system-architecture) · [RAG Assistant](#-1-ai-document--knowledge-assistant) · [ETL & Reporting](#-2-automated-etl-scraping--executive-reporting) · [Interactive Playground](#-interactive-api--playground-walkthrough) · [Eval & Benchmarks](#-automated-rag-eval--etl-benchmarks) · [Quickstart](#-60-second-quickstart)

</div>

---

## 🎯 Business Value & Client Pitch

| Automation Pillar | What It Automates | Client ROI Angle |
| :--- | :--- | :--- |
| **🧠 AI Document & Knowledge Assistant** | Ingests PDFs, Notion JSON/Markdown & CSVs; indexes in Qdrant/pgvector; streams cited answers; tracks per-query token USD cost; runs automated hallucination tests | *"I don't just wrap OpenAI—I build accurate, auditable AI tools that cite your real company data and track token costs."* |
| **📊 Automated ETL & Executive Reporting** | Pulls daily revenue from Shopify/Stripe/Google Sheets + async scrapes competitor sites with retries; deduplicates via DuckDB; flags anomalies; pushes PDF + Slack/Email reports | *"I automate manual spreadsheet and reporting work so your team saves 10+ hours every week."* |

---

## 🏗 System Architecture

```mermaid
flowchart LR
    subgraph Sources["Company Data & External Feeds"]
        Docs["PDFs · Notion JSON · CSV · Markdown"]
        Rev["Shopify · Stripe · Google Sheets"]
        Web["Competitor Pricing Pages"]
    end

    subgraph RAG["Pillar 1: Auditable RAG Engine"]
        Ingest["Chunker & Embedder<br/>(OpenAI / LocalHash-384)"]
        Vec[("Qdrant / pgvector<br/>Cosine + Lexical Rerank")]
        Guard["Relevance Guardrail<br/>+ Citation Grounding + Cost Tracker"]
    end

    subgraph ETL["Pillar 2: Automated ETL Pipeline"]
        Scrape["HTTPX Async Scraper<br/>(Exponential Retry + Jitter)"]
        Duck[("DuckDB + Pandas<br/>Deduplicate & Anomaly Detect")]
        Report["ReportLab PDF + Slack Blocks<br/>+ Failure Alerts"]
    end

    Docs --> Ingest --> Vec --> Guard
    Rev --> Duck
    Web --> Scrape --> Duck --> Report
    Guard -->|"SSE Token Stream + /docs"| API["FastAPI Service (:8000)"]
    Report -->|"GET /etl/report/latest.pdf"| API
```

<details>
<summary><strong>📁 Repository Layout (Click to expand project tree)</strong></summary>

```text
ai-rag-etl-suite/
├── src/ai_suite/
│   ├── config.py                # Pydantic Settings (Qdrant, pgvector, OpenAI, DuckDB, Slack)
│   ├── main.py                  # FastAPI service (/docs, /playground, SSE streaming, PDF download)
│   ├── rag/
│   │   ├── ingestion.py         # PDF (pypdf), CSV, Notion JSON, Markdown chunker with metadata
│   │   ├── embeddings.py        # OpenAI text-embedding-3-small + LocalHash-384 zero-cost embedder
│   │   ├── vector_store.py      # QdrantVectorStore (:memory:/cluster) + PgVectorStore (PostgreSQL)
│   │   ├── cost_tracker.py      # Per-query prompt/completion/embedding token & USD telemetry
│   │   ├── engine.py            # Citation grounding, abstention guardrails & SSE token streaming
│   │   └── eval_suite.py        # Automated accuracy, citation precision & hallucination suite
│   └── etl/
│       ├── models.py            # Pydantic v2 contracts (OrderRecord, AnomalyAlert, ExecutiveReport)
│       ├── extractors.py        # Async HTTPX scraper with backoff retries + multi-source extractors
│       ├── transform.py         # DuckDB QUALIFY ROW_NUMBER() dedup + anomaly detection
│       ├── reporting.py         # ReportLab PDF generator + Slack Block Kit + failure alerts
│       └── pipeline.py          # End-to-end ExecutiveEtlPipeline orchestrator
├── scripts/
│   └── run_benchmarks.py        # Reproducible RAG Eval + 5,000-row DuckDB ETL benchmark runner
├── tests/
│   ├── test_rag.py              # PDF ingestion, citations, cost tracking, eval & SSE streaming
│   └── test_etl.py              # HTTPX 503 retry, DuckDB dedup, anomaly flags, PDF & failure alerts
└── docker-compose.yml           # Qdrant + pgvector production services
```

</details>

---

## 🧠 1. AI Document & Knowledge Assistant

### Key Engineering Guardrails
- **Multi-Format Ingestion with Provenance**: Parses **PDF** (page metadata), **CSV** (row metadata), **Notion JSON**, and **Markdown** into overlapping chunks (`chunk_size=550`, `overlap=100`).
- **Dual Vector DB Support**: Runs out-of-the-box with **Qdrant** (`qdrant_memory` or remote `QDRANT_URL`) and includes a ready **PostgreSQL `pgvector`** HNSW/cosine-distance (`<=>`) driver (`VECTOR_STORE_DRIVER=pgvector`).
- **Anti-Hallucination Abstention Gate**: Hybrid vector + lexical overlap reranking refuses to fabricate answers when top evidence falls below `MIN_RELEVANCE_SCORE` (`0.22`), returning `abstained: true` with `citations: []`.
- **Per-Query Cost & Token Telemetry**: Tracks `prompt_tokens`, `completion_tokens`, `embedding_tokens`, and `cost_usd` per request, aggregated in `GET /api/v1/rag/metrics`.
- **Async SSE Streaming**: `POST /api/v1/rag/query/stream` streams `event: token` chunks followed by structured `citations` and `cost` metadata.

<details>
<summary><strong>🛡 Grounded RAG & Abstention Sequence Diagram (Click to view)</strong></summary>

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant API as FastAPI (/rag/query/stream)
    participant Vec as Qdrant / pgvector
    participant Guard as Grounding & Cost Guardrail

    User->>API: Ask company policy or off-topic question
    API->>Vec: Vector search + lexical overlap rerank
    Vec-->>Guard: Top-K chunks with hybrid relevance scores
    alt Max relevance < MIN_RELEVANCE_SCORE (0.22)
        Guard-->>User: Abstain cleanly (grounded=false, citations=[], cost tracked)
    else Grounded evidence found
        Guard-->>User: Stream SSE tokens with [C1], [C2] citations
        Guard-->>User: Final metadata event (citations, tokens, cost_usd, latency_ms)
    end
```

</details>

---

## 📊 2. Automated ETL, Scraping & Executive Reporting

### Pipeline Stages
1. **Extract (Async + Retries)**: Pulls daily orders from Shopify, Stripe, and Google Sheets (`OrderRecord`) while `AsyncHttpScraper` scrapes competitor pricing pages with **exponential backoff + jitter** on `429`/`5xx` failures.
2. **Validate & Deduplicate (Pydantic v2 + DuckDB)**: Normalizes emails/timestamps via Pydantic and removes cross-channel or webhook-retry duplicates in DuckDB SQL (`QUALIFY ROW_NUMBER() OVER (PARTITION BY source, external_id ...)`).
3. **Anomaly Detection**: Flags `refund_spike` (`>= 15%`), `revenue_drop` (`< 60%` trailing daily average), and `competitor_undercut` (`> 15%` below our SKU price).
4. **Executive PDF & Alerting**: Renders a styled **ReportLab PDF** (`GET /api/v1/etl/report/latest.pdf`), builds **Slack Block Kit** notifications, and dispatches **failure alerts** if any stage throws.

<details>
<summary><strong>⚙️ ETL & Anomaly Detection Flow (Click to view diagram)</strong></summary>

```mermaid
flowchart TD
    A["Shopify · Stripe · Google Sheets"] --> C["Pydantic v2 Validation"]
    B["Competitor HTML (HTTPX + Retry)"] --> C
    C --> D["DuckDB SQL: QUALIFY ROW_NUMBER() Dedup"]
    D --> E{"Anomaly Detector"}
    E -->|"Refund >= 15%"| F["Flag refund_spike"]
    E -->|"Competitor -15%"| G["Flag competitor_undercut"]
    E -->|"Daily Rev -40%"| H["Flag revenue_drop"]
    F & G & H --> I["Generate Executive PDF + Slack Blocks"]
    C -.->|"Stage Exception"| J["Dispatch Failure Alert"]
```

</details>

---

## 🧪 Interactive API & Playground Walkthrough

Start the FastAPI service and open either interactive interface:
- **Control Center Playground**: [`http://127.0.0.1:8000/playground`](http://127.0.0.1:8000/playground)
- **OpenAPI / Swagger UI**: [`http://127.0.0.1:8000/docs`](http://127.0.0.1:8000/docs)

<details>
<summary><strong>🛠 Interactive cURL Walkthrough (Ingest, Stream RAG, Run Eval, Download PDF)</strong></summary>

```bash
# 1. Stream a grounded RAG response with citations & cost telemetry
curl -N -X POST http://127.0.0.1:8000/api/v1/rag/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What uptime SLA and encryption standard do Enterprise customers receive?"}'

# 2. Run the automated accuracy & anti-hallucination evaluation suite
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/eval | jq .

# 3. Upload a custom CSV / PDF / Markdown document into Qdrant
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/ingest \
  -F "file=@./your-handbook.pdf" | jq .

# 4. Run the daily ETL pipeline (deduplicate + scrape + anomalies + PDF)
curl -s -X POST http://127.0.0.1:8000/api/v1/etl/run | jq .

# 5. Download the generated executive PDF report
curl -o executive-report.pdf http://127.0.0.1:8000/api/v1/etl/report/latest.pdf
```

</details>

---

## 📈 Automated RAG Eval & ETL Benchmarks

Reproducibly measured locally on **Python `3.12.15` (`Darwin arm64`)** via `scripts/run_benchmarks.py`:

### 1. RAG Accuracy & Hallucination Evaluation (`5` Golden + Adversarial Cases)

| Metric | Measured Result | Meaning |
| :--- | :---: | :--- |
| **Test Cases Passed** | **`5 / 5` (100%)** | All grounded & adversarial trap questions handled accurately |
| **Retrieval Hit Rate** | **`1.0` (100%)** | Expected source document retrieved in top-K citations |
| **Keyword Recall** | **`1.0` (100%)** | Required factual tokens present in grounded answer + citations |
| **Citation Precision** | **`1.0` (100%)** | Every `[C#]` tag in the response resolves to a real retrieved chunk |
| **Abstention Accuracy / Hallucination Rate** | **`100%` / `0.0%`** | Zero fabricated answers on out-of-scope questions |
| **Avg Latency / Total Eval Cost** | **`1.76 ms` / `$0.00021141`** | Sub-2ms local retrieval + tracked token cost telemetry |

### 2. DuckDB ETL & PDF Reporting Benchmark (`5,000` Multi-Source Rows)

| Metric | Measured Result |
| :--- | :---: |
| **Raw Multi-Source Rows Ingested** | `5,000` (Shopify, Stripe, Google Sheets) |
| **Deduplicated Rows / Duplicates Removed** | `4,250` (`750` exact duplicates removed) |
| **Anomalies Flagged & Competitor Scrapes** | `2` anomalies + HTTPX 503 retry recovery |
| **End-to-End Pipeline Duration & Throughput** | **`480.17 ms` (`10,413 rows/sec`)** |
| **Generated Executive PDF Size** | `2,703 bytes` |

```mermaid
xychart-beta
    title "RAG Automated Evaluation Scorecard (%)"
    x-axis ["Cases Passed", "Retrieval Hit", "Keyword Recall", "Citation Precision", "Abstention Acc", "Hallucinations"]
    y-axis "Percentage (%)" 0 --> 105
    bar [100, 100, 100, 100, 100, 0]
```

---

## 🚀 60-Second Quickstart

### Zero-Infra Local Mode (No API Key or Docker Required)
```bash
git clone https://github.com/kunvarsingh/ai-rag-etl-suite.git
cd ai-rag-etl-suite

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Start FastAPI server (Playground at /playground, Swagger at /docs)
PYTHONPATH=src uvicorn ai_suite.main:app --reload --port 8000
```

### Run Verification Suite & Benchmarks
```bash
ruff check src tests scripts
pytest -v tests
PYTHONPATH=src python scripts/run_benchmarks.py
```

### Production Mode (OpenAI + Qdrant / pgvector + Slack Webhooks)
<details>
<summary><strong>🐳 Click for Docker Compose & Production `.env` configuration</strong></summary>

```bash
cp .env.example .env
# Configure OPENAI_API_KEY, VECTOR_STORE_DRIVER=qdrant (or pgvector), and SLACK_WEBHOOK_URL

docker compose up -d
uv pip install -e ".[postgres,playwright]"
PYTHONPATH=src uvicorn ai_suite.main:app --host 0.0.0.0 --port 8000
```

</details>

---

<div align="center">

Built by **[Kunvar Singh](https://github.com/kunvarsingh)** · Auditable AI + High-ROI Business Automation

</div>
