from ai_suite.rag.models import QueryCost, RagMetrics

# USD prices per 1M tokens
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "grounded-extractive-mock": (0.15, 0.60),
}
EMBED_PRICING_PER_1M: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "local-hash-384": 0.02,
}


def estimate_tokens(text: str) -> int:
    """Fast ~4-chars-per-token estimator for deterministic telemetry & budget checks."""
    return max(1, (len(text) + 3) // 4) if text else 0


def compute_query_cost(
    *,
    model: str,
    embed_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    embedding_tokens: int,
) -> QueryCost:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    embed_price = EMBED_PRICING_PER_1M.get(embed_model, 0.02)

    usd = (
        (prompt_tokens / 1_000_000) * in_price
        + (completion_tokens / 1_000_000) * out_price
        + (embedding_tokens / 1_000_000) * embed_price
    )
    return QueryCost(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        embedding_tokens=embedding_tokens,
        total_tokens=prompt_tokens + completion_tokens + embedding_tokens,
        cost_usd=round(usd, 8),
    )


class CostTelemetryRegistry:
    def __init__(self) -> None:
        self.total_queries = 0
        self.grounded_queries = 0
        self.abstained_queries = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.total_latency_ms = 0.0

    def record(self, *, grounded: bool, abstained: bool, cost: QueryCost, latency_ms: float) -> None:
        self.total_queries += 1
        if grounded:
            self.grounded_queries += 1
        if abstained:
            self.abstained_queries += 1
        self.total_tokens += cost.total_tokens
        self.total_cost_usd += cost.cost_usd
        self.total_latency_ms += latency_ms

    def snapshot(self) -> RagMetrics:
        avg_latency = (
            round(self.total_latency_ms / self.total_queries, 2) if self.total_queries else 0.0
        )
        return RagMetrics(
            total_queries=self.total_queries,
            grounded_queries=self.grounded_queries,
            abstained_queries=self.abstained_queries,
            total_tokens=self.total_tokens,
            total_cost_usd=round(self.total_cost_usd, 8),
            avg_latency_ms=avg_latency,
        )
