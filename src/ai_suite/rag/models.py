from datetime import UTC, datetime

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_name: str
    source_type: str  # "pdf" | "csv" | "notion" | "markdown" | "text"
    text: str
    chunk_index: int
    metadata: dict[str, str | int | float] = Field(default_factory=dict)


class IngestionResult(BaseModel):
    doc_id: str
    source_name: str
    source_type: str
    chunks_indexed: int
    total_characters: int
    embedding_tokens: int
    embedding_cost_usd: float


class Citation(BaseModel):
    citation_id: str
    doc_id: str
    source_name: str
    chunk_index: int
    relevance_score: float
    excerpt: str
    metadata: dict[str, str | int | float] = Field(default_factory=dict)


class QueryCost(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    embedding_tokens: int
    total_tokens: int
    cost_usd: float


class RagResponse(BaseModel):
    query: str
    answer: str
    grounded: bool
    abstained: bool
    citations: list[Citation]
    cost: QueryCost
    latency_ms: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RagMetrics(BaseModel):
    total_queries: int
    grounded_queries: int
    abstained_queries: int
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float


class EvalCase(BaseModel):
    case_id: str
    question: str
    expected_doc_id: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class EvalCaseResult(BaseModel):
    case_id: str
    question: str
    retrieval_hit: bool
    keyword_recall: float
    citation_valid: bool
    abstention_correct: bool
    passed: bool
    cost_usd: float
    latency_ms: float


class EvalReport(BaseModel):
    total_cases: int
    passed_cases: int
    retrieval_hit_rate: float
    avg_keyword_recall: float
    citation_precision: float
    abstention_accuracy: float
    hallucination_rate: float
    total_cost_usd: float
    avg_latency_ms: float
    results: list[EvalCaseResult]
