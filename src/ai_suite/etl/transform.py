import duckdb
import pandas as pd

from ai_suite.etl.models import (
    AnomalyAlert,
    ChannelSummary,
    CompetitorPriceRecord,
    OrderRecord,
)


def deduplicate_and_summarize(
    orders: list[OrderRecord],
    competitors: list[CompetitorPriceRecord],
    *,
    duckdb_path: str = ":memory:",
) -> tuple[int, list[ChannelSummary], list[AnomalyAlert], float, float, float]:
    """
    Uses DuckDB SQL + Pandas to deduplicate multi-source order streams, compute per-channel KPIs,
    and flag revenue/refund/competitor anomalies.
    """
    if not orders:
        return 0, [], [], 0.0, 0.0, 0.0

    raw_df = pd.DataFrame([o.model_dump() for o in orders])
    con = duckdb.connect(duckdb_path)
    try:
        con.register("raw_orders", raw_df)
        dedup_df = con.execute(
            """
            SELECT source, external_id, customer_email, amount_usd, status, occurred_at
            FROM raw_orders
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY source, external_id
                ORDER BY occurred_at DESC
            ) = 1
            """
        ).df()

        channel_rows = con.execute(
            """
            SELECT
                source,
                COUNT(*) AS orders_count,
                ROUND(SUM(amount_usd), 2) AS gross_revenue_usd,
                ROUND(SUM(CASE WHEN status = 'refunded' THEN amount_usd ELSE 0 END), 2) AS refunded_usd,
                ROUND(SUM(CASE WHEN status = 'paid' THEN amount_usd ELSE 0 END), 2) AS net_revenue_usd
            FROM dedup_df
            GROUP BY source
            ORDER BY net_revenue_usd DESC
            """
        ).fetchall()

        daily_rows = con.execute(
            """
            SELECT
                DATE_TRUNC('day', occurred_at) AS day_bucket,
                SUM(CASE WHEN status = 'paid' THEN amount_usd ELSE 0 END) AS daily_net
            FROM dedup_df
            GROUP BY day_bucket
            ORDER BY day_bucket ASC
            """
        ).fetchall()
    finally:
        con.close()

    channels = [
        ChannelSummary(
            source=str(r[0]),
            orders_count=int(r[1]),
            gross_revenue_usd=float(r[2] or 0.0),
            refunded_usd=float(r[3] or 0.0),
            net_revenue_usd=float(r[4] or 0.0),
        )
        for r in channel_rows
    ]

    total_gross = round(sum(c.gross_revenue_usd for c in channels), 2)
    total_refunded = round(sum(c.refunded_usd for c in channels), 2)
    total_net = round(sum(c.net_revenue_usd for c in channels), 2)
    refund_rate_pct = round((total_refunded / total_gross) * 100, 2) if total_gross > 0 else 0.0

    anomalies: list[AnomalyAlert] = []
    if refund_rate_pct >= 15.0:
        anomalies.append(
            AnomalyAlert(
                severity="high",
                category="refund_spike",
                title="Elevated Refund Rate Detected",
                metric_value=refund_rate_pct,
                threshold=15.0,
                details=f"Refunds represent {refund_rate_pct:.1f}% of gross revenue (${total_refunded:.2f}).",
            )
        )

    if len(daily_rows) >= 2:
        prev_avg = sum(float(r[1] or 0.0) for r in daily_rows[:-1]) / (len(daily_rows) - 1)
        latest = float(daily_rows[-1][1] or 0.0)
        if prev_avg > 0 and latest < prev_avg * 0.6:
            drop_pct = round(((prev_avg - latest) / prev_avg) * 100, 1)
            anomalies.append(
                AnomalyAlert(
                    severity="high",
                    category="revenue_drop",
                    title="Daily Net Revenue Drop vs Trailing Average",
                    metric_value=latest,
                    threshold=round(prev_avg * 0.6, 2),
                    details=f"Latest day net revenue (${latest:.2f}) is {drop_pct}% below trailing daily avg (${prev_avg:.2f}).",
                )
            )

    for comp in competitors:
        if comp.price_usd < comp.our_price_usd * 0.85:
            diff_pct = round(((comp.our_price_usd - comp.price_usd) / comp.our_price_usd) * 100, 1)
            anomalies.append(
                AnomalyAlert(
                    severity="medium",
                    category="competitor_undercut",
                    title=f"{comp.competitor} Undercut on {comp.product_name}",
                    metric_value=comp.price_usd,
                    threshold=round(comp.our_price_usd * 0.85, 2),
                    details=f"{comp.competitor} priced at ${comp.price_usd:.2f} vs our ${comp.our_price_usd:.2f} (-{diff_pct}%).",
                )
            )

    return len(dedup_df), channels, anomalies, total_gross, total_net, refund_rate_pct
