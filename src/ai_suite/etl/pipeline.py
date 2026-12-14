import asyncio
import time
import uuid
from pathlib import Path

import httpx

from ai_suite.etl.extractors import (
    AsyncHttpScraper,
    build_mock_competitor_transport,
    build_sample_multi_source_orders,
)
from ai_suite.etl.models import CompetitorPriceRecord, ExecutiveReport, OrderRecord
from ai_suite.etl.reporting import (
    dispatch_notifications,
    render_executive_pdf,
    send_failure_alert,
)
from ai_suite.etl.transform import deduplicate_and_summarize


class ExecutiveEtlPipeline:
    """
    End-to-end automated ETL pipeline:
    1. Multi-source extract (Shopify/Stripe/Sheets + async retrying HTML competitor scraper)
    2. Pydantic validation + DuckDB SQL deduplication + anomaly detection
    3. Formatted Executive PDF generation + Slack/Email dispatch + failure alerts
    """

    def __init__(
        self,
        *,
        report_dir: Path = Path("./artifacts/reports"),
        duckdb_path: str = ":memory:",
        slack_webhook_url: str = "",
        alert_email_to: str = "ops@company.local",
        scraper_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.report_dir = report_dir
        self.duckdb_path = duckdb_path
        self.slack_webhook_url = slack_webhook_url
        self.alert_email_to = alert_email_to
        self.scraper = AsyncHttpScraper(transport=scraper_transport or build_mock_competitor_transport())
        self.history: list[ExecutiveReport] = []
        self.failure_alerts: list[dict[str, str]] = []

    async def run_once(
        self,
        *,
        orders_override: list[OrderRecord] | None = None,
        simulate_failure: bool = False,
    ) -> ExecutiveReport:
        t0 = time.perf_counter()
        run_id = f"etl_{uuid.uuid4().hex[:8]}"
        stage = "extract"

        try:
            if simulate_failure:
                raise RuntimeError("Simulated upstream connector timeout during extract")

            orders = orders_override if orders_override is not None else build_sample_multi_source_orders()

            # Async scrape competitor pricing with automatic transient 503 retry recovery
            targets = [
                ("RivalAlpha", "SKU-PRO", "https://rival-alpha.example.com/flaky-pricing", 199.0),
                ("RivalBeta", "SKU-ENT", "https://rival-beta.example.com/enterprise", 499.0),
            ]
            html_pages = await asyncio.gather(*(self.scraper.fetch_text(u) for _, _, u, _ in targets))
            competitors: list[CompetitorPriceRecord] = [
                self.scraper.parse_competitor_html(html, competitor=comp, sku=sku, our_price_usd=our_price)
                for html, (comp, sku, _, our_price) in zip(html_pages, targets, strict=True)
            ]

            stage = "transform"
            dedup_count, channels, anomalies, total_gross, total_net, refund_rate = (
                deduplicate_and_summarize(orders, competitors, duckdb_path=self.duckdb_path)
            )

            stage = "report"
            pdf_file = self.report_dir / f"{run_id}.pdf"
            draft = ExecutiveReport(
                run_id=run_id,
                raw_records_ingested=len(orders),
                deduplicated_records=dedup_count,
                duplicates_removed=len(orders) - dedup_count,
                total_gross_revenue_usd=total_gross,
                total_net_revenue_usd=total_net,
                refund_rate_pct=refund_rate,
                channels=channels,
                anomalies=anomalies,
                competitor_benchmarks=competitors,
                pdf_path=str(pdf_file),
                slack_dispatched=False,
                email_dispatched=False,
                duration_ms=0.0,
            )
            render_executive_pdf(draft, pdf_file)
            slack_ok, email_ok = await dispatch_notifications(
                draft,
                slack_webhook_url=self.slack_webhook_url,
                alert_email_to=self.alert_email_to,
            )
            draft.slack_dispatched = slack_ok
            draft.email_dispatched = email_ok
            draft.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            self.history.append(draft)
            return draft
        except Exception as exc:
            alert = await send_failure_alert(
                stage=stage, error=str(exc), slack_webhook_url=self.slack_webhook_url
            )
            self.failure_alerts.append(alert)
            raise
