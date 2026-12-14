from pathlib import Path

import httpx
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ai_suite.etl.models import ExecutiveReport


def render_executive_pdf(report: ExecutiveReport, output_path: Path) -> Path:
    """Generate a formatted executive PDF report with KPI summary, channels, and anomaly alerts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER)
    styles = getSampleStyleSheet()
    elements: list[object] = []

    elements.append(Paragraph("Executive Revenue & Competitive Intelligence Report", styles["Title"]))
    elements.append(
        Paragraph(
            f"Run ID: {report.run_id} | Generated: {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 14))

    kpi_table = Table(
        [
            ["Metric", "Value"],
            ["Raw Records Ingested", str(report.raw_records_ingested)],
            ["Deduplicated Records", f"{report.deduplicated_records} (-{report.duplicates_removed} dupes)"],
            ["Gross Revenue", f"${report.total_gross_revenue_usd:,.2f}"],
            ["Net Revenue", f"${report.total_net_revenue_usd:,.2f}"],
            ["Refund Rate", f"{report.refund_rate_pct:.2f}%"],
            ["Anomalies Flagged", str(len(report.anomalies))],
        ],
        colWidths=[220, 260],
    )
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(kpi_table)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Channel Breakdown", styles["Heading2"]))
    chan_rows = [["Channel", "Orders", "Gross USD", "Refunded USD", "Net USD"]]
    for ch in report.channels:
        chan_rows.append(
            [
                ch.source,
                str(ch.orders_count),
                f"${ch.gross_revenue_usd:,.2f}",
                f"${ch.refunded_usd:,.2f}",
                f"${ch.net_revenue_usd:,.2f}",
            ]
        )
    chan_table = Table(chan_rows, colWidths=[110, 70, 100, 100, 100])
    chan_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(chan_table)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Flagged Anomalies", styles["Heading2"]))
    if not report.anomalies:
        elements.append(Paragraph("No anomalies detected in this run.", styles["Normal"]))
    else:
        for alert in report.anomalies:
            elements.append(
                Paragraph(
                    f"<b>[{alert.severity.upper()}] {alert.title}</b>: {alert.details}",
                    styles["Normal"],
                )
            )
            elements.append(Spacer(1, 4))

    doc.build(elements)
    return output_path


def build_slack_blocks(report: ExecutiveReport) -> dict[str, object]:
    anomaly_lines = (
        "\n".join(f"• *[{a.severity.upper()}]* {a.title}: {a.details}" for a in report.anomalies)
        or "• None detected"
    )
    return {
        "text": f"Daily Executive Report ({report.run_id}): Net ${report.total_net_revenue_usd:,.2f}",
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"Executive ETL Report — {report.run_id}"},
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Net Revenue:*\n${report.total_net_revenue_usd:,.2f}"},
                    {"type": "mrkdwn", "text": f"*Refund Rate:*\n{report.refund_rate_pct:.2f}%"},
                    {
                        "type": "mrkdwn",
                        "text": f"*Deduplicated:*\n{report.deduplicated_records} (-{report.duplicates_removed} dupes)",
                    },
                    {"type": "mrkdwn", "text": f"*PDF Artifact:*\n`{report.pdf_path}`"},
                ],
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Anomalies Flagged:*\n{anomaly_lines}"},
            },
        ],
    }


async def dispatch_notifications(
    report: ExecutiveReport, *, slack_webhook_url: str = "", alert_email_to: str = ""
) -> tuple[bool, bool]:
    slack_ok = False
    email_ok = bool(alert_email_to)
    if slack_webhook_url:
        payload = build_slack_blocks(report)
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(slack_webhook_url, json=payload)
            slack_ok = resp.status_code < 300
    return slack_ok, email_ok


async def send_failure_alert(*, stage: str, error: str, slack_webhook_url: str = "") -> dict[str, str]:
    payload = {
        "status": "FAILED",
        "stage": stage,
        "error": error,
        "text": f":rotating_light: ETL Pipeline Failed at stage `{stage}`: {error}",
    }
    if slack_webhook_url:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(slack_webhook_url, json={"text": payload["text"]})
    return payload
