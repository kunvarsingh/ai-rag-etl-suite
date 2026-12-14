from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from ai_suite.config import Settings, get_settings
from ai_suite.etl.pipeline import ExecutiveEtlPipeline
from ai_suite.etl.reporting import build_slack_blocks
from ai_suite.rag.embeddings import LocalHashEmbeddingProvider, OpenAIEmbeddingProvider
from ai_suite.rag.engine import RagAssistant
from ai_suite.rag.eval_suite import build_default_eval_corpus, run_rag_evaluation
from ai_suite.rag.vector_store import PgVectorStore, QdrantVectorStore

PLAYGROUND_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AI Knowledge Assistant & Executive ETL Control Center</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }
    .grid { max-width: 960px; margin: 0 auto; display: grid; gap: 18px; }
    .card { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 20px; }
    input, button { padding: 9px 12px; border-radius: 8px; border: 1px solid #374151; background: #0f172a; color: #f8fafc; }
    button { background: #4f46e5; border-color: #4f46e5; cursor: pointer; font-weight: 600; }
    button.secondary { background: #1e293b; border-color: #334155; }
    pre { background: #020617; border: 1px solid #1e293b; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 13px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  </style>
</head>
<body>
  <div class="grid">
    <div class="card">
      <h2 style="margin-top:0;">🤖 AI Document RAG (Citations + Cost + Eval)</h2>
      <div class="row">
        <input id="q" style="flex:1;min-width:260px;" value="What uptime SLA and encryption standard do Enterprise customers receive?" />
        <button onclick="askRag()">Stream RAG Answer</button>
        <button class="secondary" onclick="runEval()">Run Accuracy Eval</button>
      </div>
      <pre id="ragOut">Click "Stream RAG Answer" to watch SSE token streaming + citations + USD cost...</pre>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">📊 Automated ETL, Scraping & PDF Executive Report</h2>
      <div class="row">
        <button onclick="runEtl()">Run Daily ETL & Generate PDF</button>
        <a href="/api/v1/etl/report/latest.pdf" target="_blank" style="color:#818cf8;">Download Latest PDF Report</a>
        <a href="/docs" target="_blank" style="color:#34d399;">OpenAPI / Swagger Docs</a>
      </div>
      <pre id="etlOut">Click "Run Daily ETL & Generate PDF" to deduplicate Shopify/Stripe/Sheets + scrape competitors + flag anomalies...</pre>
    </div>
  </div>
  <script>
    async function askRag() {
      const out = document.getElementById('ragOut');
      out.textContent = '';
      const res = await fetch('/api/v1/rag/query/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ question: document.getElementById('q').value })
      });
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        out.textContent += dec.decode(value);
      }
    }
    async function runEval() {
      const res = await fetch('/api/v1/rag/eval', { method: 'POST' });
      document.getElementById('ragOut').textContent = JSON.stringify(await res.json(), null, 2);
    }
    async function runEtl() {
      const res = await fetch('/api/v1/etl/run', { method: 'POST' });
      document.getElementById('etlOut').textContent = JSON.stringify(await res.json(), null, 2);
    }
  </script>
</body>
</html>"""


class QueryRequest(BaseModel):
    question: str


class EtlRunRequest(BaseModel):
    simulate_failure: bool = False


def create_app(settings_override: Settings | None = None) -> FastAPI:
    settings = settings_override or get_settings()

    embedder = (
        OpenAIEmbeddingProvider(settings.openai_api_key, settings.openai_embed_model)
        if settings.openai_api_key
        else LocalHashEmbeddingProvider()
    )

    if settings.vector_store_driver == "pgvector":
        vector_store = PgVectorStore(settings.database_url, dimension=embedder.dimension)
    elif settings.vector_store_driver == "qdrant":
        vector_store = QdrantVectorStore(url=settings.qdrant_url, dimension=embedder.dimension)
    else:
        vector_store = QdrantVectorStore(dimension=embedder.dimension)

    rag = RagAssistant(
        embedder=embedder,
        vector_store=vector_store,
        openai_api_key=settings.openai_api_key,
        chat_model=settings.openai_chat_model,
        min_relevance_score=settings.min_relevance_score,
        top_k=settings.top_k_chunks,
    )
    etl = ExecutiveEtlPipeline(
        report_dir=settings.report_output_dir,
        duckdb_path=settings.duckdb_path,
        slack_webhook_url=settings.slack_webhook_url,
        alert_email_to=settings.alert_email_to,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if rag.vector_store.count() == 0:
            for doc_id, filename, raw in build_default_eval_corpus():
                await rag.ingest_document(raw, filename, doc_id=doc_id)
        yield

    app = FastAPI(
        title="AI Knowledge Assistant & Executive ETL Suite",
        description="RAG Assistant with Citations, Guardrails, Cost Tracking & Eval + Automated Multi-Source ETL, Scraping & Executive PDF Reporting.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.rag = rag
    app.state.etl = etl

    @app.get("/health", tags=["System"])
    async def health():
        return {
            "status": "ok",
            "vector_store_driver": settings.vector_store_driver,
            "indexed_chunks": rag.vector_store.count(),
            "etl_runs": len(etl.history),
        }

    @app.get("/playground", response_class=HTMLResponse, tags=["System"])
    async def playground():
        return PLAYGROUND_HTML

    @app.post("/api/v1/rag/ingest", tags=["RAG Assistant"])
    async def ingest_file(file: Annotated[UploadFile, File()]):
        raw = await file.read()
        result = await rag.ingest_document(raw, file.filename or "document.txt")
        return result

    @app.post("/api/v1/rag/query", tags=["RAG Assistant"])
    async def query_rag(req: QueryRequest):
        return await rag.answer(req.question)

    @app.post("/api/v1/rag/query/stream", tags=["RAG Assistant"])
    async def stream_rag(req: QueryRequest):
        return StreamingResponse(rag.stream_answer(req.question), media_type="text/event-stream")

    @app.get("/api/v1/rag/metrics", tags=["RAG Assistant"])
    async def rag_metrics():
        return rag.get_metrics()

    @app.post("/api/v1/rag/eval", tags=["RAG Assistant"])
    async def run_eval():
        return await run_rag_evaluation(rag)

    @app.post("/api/v1/etl/run", tags=["ETL & Reporting"])
    async def run_etl(req: EtlRunRequest | None = None):
        payload = req or EtlRunRequest()
        try:
            report = await etl.run_once(simulate_failure=payload.simulate_failure)
            return {
                "report": report,
                "slack_preview": build_slack_blocks(report),
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ETL failed and alert sent: {exc}") from exc

    @app.get("/api/v1/etl/runs", tags=["ETL & Reporting"])
    async def list_etl_runs():
        return {"runs": etl.history, "failure_alerts": etl.failure_alerts}

    @app.get("/api/v1/etl/report/latest.pdf", tags=["ETL & Reporting"])
    async def download_latest_pdf():
        if not etl.history:
            raise HTTPException(status_code=404, detail="No ETL reports generated yet")
        pdf_path = Path(etl.history[-1].pdf_path)
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="PDF file not found on disk")
        return FileResponse(pdf_path, media_type="application/pdf", filename=pdf_path.name)

    return app


app = create_app()
