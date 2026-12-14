from pathlib import Path

from fastapi.testclient import TestClient

from ai_suite.config import Settings
from ai_suite.etl.pipeline import ExecutiveEtlPipeline
from ai_suite.main import create_app


async def test_etl_deduplicates_scrapes_flags_anomalies_and_builds_pdf(tmp_path: Path) -> None:
    etl = ExecutiveEtlPipeline(report_dir=tmp_path)
    report = await etl.run_once()

    # Sample extract has 8 raw rows with 2 duplicates -> 6 unique records
    assert report.raw_records_ingested == 8
    assert report.deduplicated_records == 6
    assert report.duplicates_removed == 2

    # Competitor scraping recovered from transient 503 and parsed both targets
    assert len(report.competitor_benchmarks) == 2

    # Refund spike (420 / 2318 = 18.12%) and RivalAlpha undercut ($149 vs $199) flagged
    categories = {a.category for a in report.anomalies}
    assert "refund_spike" in categories
    assert "competitor_undercut" in categories

    pdf_file = Path(report.pdf_path)
    assert pdf_file.exists()
    assert pdf_file.read_bytes().startswith(b"%PDF")


async def test_etl_failure_records_alert_and_raises(tmp_path: Path) -> None:
    etl = ExecutiveEtlPipeline(report_dir=tmp_path)
    raised = False
    try:
        await etl.run_once(simulate_failure=True)
    except RuntimeError:
        raised = True

    assert raised is True
    assert len(etl.failure_alerts) == 1
    assert etl.failure_alerts[0]["stage"] == "extract"
    assert etl.failure_alerts[0]["status"] == "FAILED"


def test_fastapi_etl_run_and_pdf_download(tmp_path: Path) -> None:
    settings = Settings(report_output_dir=tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        run_res = client.post("/api/v1/etl/run", json={"simulate_failure": False})
        assert run_res.status_code == 200
        data = run_res.json()
        assert data["report"]["duplicates_removed"] == 2
        assert "blocks" in data["slack_preview"]

        pdf_res = client.get("/api/v1/etl/report/latest.pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF")
