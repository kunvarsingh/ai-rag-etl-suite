import asyncio
import json
import platform
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_suite.etl.models import OrderRecord
from ai_suite.etl.pipeline import ExecutiveEtlPipeline
from ai_suite.rag.eval_suite import run_rag_evaluation


async def main() -> None:
    eval_report = await run_rag_evaluation()

    with tempfile.TemporaryDirectory() as tmpdir:
        etl = ExecutiveEtlPipeline(report_dir=Path(tmpdir))
        # Generate 5,000 multi-source records with 15% duplicates to benchmark DuckDB ETL throughput
        now = datetime.now(UTC)
        batch: list[OrderRecord] = []
        sources = ["shopify", "stripe", "google_sheets"]
        for i in range(5000):
            unique_idx = i % 4250  # 750 exact same-source duplicates
            batch.append(
                OrderRecord(
                    source=sources[unique_idx % 3],  # type: ignore[arg-type]
                    external_id=f"ord_{unique_idx}",
                    customer_email=f"user{unique_idx % 500}@example.com",
                    amount_usd=float(50 + (unique_idx % 400)),
                    status="refunded" if unique_idx % 6 == 0 else "paid",
                    occurred_at=now - timedelta(hours=unique_idx % 72),
                )
            )
        etl_report = await etl.run_once(orders_override=batch)
        pdf_size_bytes = Path(etl_report.pdf_path).stat().st_size

    output = {
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
        },
        "rag_evaluation": {
            "total_cases": eval_report.total_cases,
            "passed_cases": eval_report.passed_cases,
            "retrieval_hit_rate": eval_report.retrieval_hit_rate,
            "avg_keyword_recall": eval_report.avg_keyword_recall,
            "citation_precision": eval_report.citation_precision,
            "abstention_accuracy": eval_report.abstention_accuracy,
            "hallucination_rate": eval_report.hallucination_rate,
            "avg_latency_ms": eval_report.avg_latency_ms,
            "total_cost_usd": eval_report.total_cost_usd,
        },
        "etl_5000_row_benchmark": {
            "raw_records_ingested": etl_report.raw_records_ingested,
            "deduplicated_records": etl_report.deduplicated_records,
            "duplicates_removed": etl_report.duplicates_removed,
            "anomalies_flagged": len(etl_report.anomalies),
            "duration_ms": etl_report.duration_ms,
            "rows_per_sec": round((etl_report.raw_records_ingested / etl_report.duration_ms) * 1000),
            "pdf_bytes": pdf_size_bytes,
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
