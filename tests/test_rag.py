import io

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from ai_suite.config import Settings
from ai_suite.main import create_app
from ai_suite.rag.engine import RagAssistant
from ai_suite.rag.eval_suite import run_rag_evaluation


def _make_sample_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, text)
    c.save()
    return buf.getvalue()


async def test_rag_pdf_ingestion_citations_cost_and_guardrails() -> None:
    rag = RagAssistant(min_relevance_score=0.22)

    pdf_bytes = _make_sample_pdf_bytes(
        "Enterprise Backup Policy: Daily encrypted snapshots are retained for 90 days across US and EU regions."
    )
    ingest_res = await rag.ingest_document(pdf_bytes, "backup-policy.pdf", doc_id="doc_backup")
    assert ingest_res.source_type == "pdf"
    assert ingest_res.chunks_indexed >= 1
    assert ingest_res.embedding_cost_usd > 0

    answered = await rag.answer("How many days are encrypted backup snapshots retained?")
    assert answered.grounded is True
    assert answered.abstained is False
    assert len(answered.citations) >= 1
    assert answered.citations[0].doc_id == "doc_backup"
    assert "[C1]" in answered.answer
    assert answered.cost.cost_usd > 0

    abstained = await rag.answer("What is the secret formula for Martian rocket fuel?")
    assert abstained.abstained is True
    assert abstained.grounded is False
    assert abstained.citations == []

    metrics = rag.get_metrics()
    assert metrics.total_queries == 2
    assert metrics.grounded_queries == 1
    assert metrics.abstained_queries == 1


async def test_rag_automated_eval_suite_passes_without_hallucinations() -> None:
    report = await run_rag_evaluation()
    assert report.total_cases == 5
    assert report.passed_cases == 5
    assert report.hallucination_rate == 0.0
    assert report.abstention_accuracy == 1.0
    assert report.citation_precision == 1.0


def test_fastapi_rag_sse_streaming_endpoint(tmp_path) -> None:
    settings = Settings(report_output_dir=tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/rag/query/stream",
            json={"question": "What uptime SLA and encryption standard do Enterprise customers receive?"},
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: token" in body
        assert "event: metadata" in body
        assert "event: done" in body
        assert "99.95%" in body
