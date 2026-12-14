from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class OrderRecord(BaseModel):
    source: Literal["shopify", "stripe", "google_sheets"]
    external_id: str = Field(min_length=1)
    customer_email: str
    amount_usd: float = Field(ge=0)
    status: Literal["paid", "refunded", "pending"]
    occurred_at: datetime

    @field_validator("customer_email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class CompetitorPriceRecord(BaseModel):
    competitor: str
    sku: str
    product_name: str
    price_usd: float = Field(gt=0)
    our_price_usd: float = Field(gt=0)
    scraped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AnomalyAlert(BaseModel):
    severity: Literal["high", "medium", "low"]
    category: Literal["revenue_drop", "revenue_spike", "competitor_undercut", "refund_spike"]
    title: str
    metric_value: float
    threshold: float
    details: str


class ChannelSummary(BaseModel):
    source: str
    orders_count: int
    gross_revenue_usd: float
    refunded_usd: float
    net_revenue_usd: float


class ExecutiveReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    raw_records_ingested: int
    deduplicated_records: int
    duplicates_removed: int
    total_gross_revenue_usd: float
    total_net_revenue_usd: float
    refund_rate_pct: float
    channels: list[ChannelSummary]
    anomalies: list[AnomalyAlert]
    competitor_benchmarks: list[CompetitorPriceRecord]
    pdf_path: str
    slack_dispatched: bool
    email_dispatched: bool
    duration_ms: float
