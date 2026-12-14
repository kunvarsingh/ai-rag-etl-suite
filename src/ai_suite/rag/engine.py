import asyncio
import json
import re
import time
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from ai_suite.rag.cost_tracker import CostTelemetryRegistry, compute_query_cost, estimate_tokens
from ai_suite.rag.embeddings import EmbeddingProvider, LocalHashEmbeddingProvider
from ai_suite.rag.ingestion import ingest_bytes
from ai_suite.rag.models import Citation, IngestionResult, RagMetrics, RagResponse
from ai_suite.rag.vector_store import QdrantVectorStore, RetrievedChunk, VectorStore

WORD_RE = re.compile(r"[a-z0-9]+")
QUERY_STOPWORDS = frozenset(
    {"how", "much", "many", "does", "the", "and", "are", "what", "when", "for", "our", "is"}
)


def _lexical_overlap_boost(query: str, text: str) -> float:
    q_terms = {
        t for t in WORD_RE.findall(query.lower()) if len(t) > 2 and t not in QUERY_STOPWORDS
    }
    if not q_terms:
        return 0.0
    t_terms = set(WORD_RE.findall(text.lower()))
    return len(q_terms & t_terms) / len(q_terms)


class RagAssistant:
    """
    Production RAG assistant with strict citation grounding, relevance abstention guardrails,
    per-query token cost tracking, and async SSE streaming.
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        openai_api_key: str = "",
        chat_model: str = "gpt-4o-mini",
        min_relevance_score: float = 0.22,
        top_k: int = 4,
    ) -> None:
        self.embedder: EmbeddingProvider = embedder or LocalHashEmbeddingProvider()
        self.vector_store: VectorStore = vector_store or QdrantVectorStore(
            dimension=self.embedder.dimension
        )
        self.openai_client = AsyncOpenAI(api_key=openai_api_key) if openai_api_key else None
        self.chat_model = chat_model if openai_api_key else "grounded-extractive-mock"
        self.min_relevance_score = min_relevance_score
        self.top_k = top_k
        self.telemetry = CostTelemetryRegistry()

    async def ingest_document(
        self, raw_bytes: bytes, source_name: str, doc_id: str | None = None
    ) -> IngestionResult:
        chunks = ingest_bytes(raw_bytes, source_name, doc_id=doc_id)
        if not chunks:
            return IngestionResult(
                doc_id=doc_id or "empty",
                source_name=source_name,
                source_type="text",
                chunks_indexed=0,
                total_characters=0,
                embedding_tokens=0,
                embedding_cost_usd=0.0,
            )

        texts = [c.text for c in chunks]
        vectors = await self.embedder.embed_texts(texts)
        self.vector_store.upsert(chunks, vectors)

        embed_tokens = sum(estimate_tokens(t) for t in texts)
        cost = compute_query_cost(
            model=self.chat_model,
            embed_model=self.embedder.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            embedding_tokens=embed_tokens,
        )
        return IngestionResult(
            doc_id=chunks[0].doc_id,
            source_name=source_name,
            source_type=chunks[0].source_type,
            chunks_indexed=len(chunks),
            total_characters=sum(len(t) for t in texts),
            embedding_tokens=embed_tokens,
            embedding_cost_usd=cost.cost_usd,
        )

    async def _retrieve(self, query: str) -> tuple[list[RetrievedChunk], int]:
        q_vec = (await self.embedder.embed_texts([query]))[0]
        candidates = self.vector_store.search(q_vec, top_k=max(self.top_k * 2, 8))

        reranked: list[RetrievedChunk] = []
        for item in candidates:
            lex = _lexical_overlap_boost(query, item.chunk.text)
            hybrid_score = round(min(1.0, 0.72 * max(0.0, item.score) + 0.28 * lex), 4)
            reranked.append(RetrievedChunk(chunk=item.chunk, score=hybrid_score))

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[: self.top_k], estimate_tokens(query)

    def _build_citations(self, hits: list[RetrievedChunk]) -> list[Citation]:
        citations: list[Citation] = []
        for idx, hit in enumerate(hits, start=1):
            excerpt = hit.chunk.text[:220] + ("..." if len(hit.chunk.text) > 220 else "")
            citations.append(
                Citation(
                    citation_id=f"C{idx}",
                    doc_id=hit.chunk.doc_id,
                    source_name=hit.chunk.source_name,
                    chunk_index=hit.chunk.chunk_index,
                    relevance_score=hit.score,
                    excerpt=excerpt,
                    metadata=hit.chunk.metadata,
                )
            )
        return citations

    async def _synthesize_answer(
        self, query: str, hits: list[RetrievedChunk], citations: list[Citation]
    ) -> tuple[str, int, int]:
        context_blocks = "\n".join(
            f"[{c.citation_id}] ({h.chunk.source_name}, chunk #{h.chunk.chunk_index}): {h.chunk.text}"
            for c, h in zip(citations, hits, strict=True)
        )
        system_prompt = (
            "You are a factual enterprise assistant. Answer ONLY using the provided context. "
            "Cite every factual statement with [C1], [C2], etc."
        )
        prompt_tokens = estimate_tokens(system_prompt + context_blocks + query)

        if self.openai_client:
            completion = await self.openai_client.chat.completions.create(
                model=self.chat_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion: {query}"},
                ],
            )
            answer = completion.choices[0].message.content or ""
            usage = completion.usage
            return (
                answer,
                usage.prompt_tokens if usage else prompt_tokens,
                usage.completion_tokens if usage else estimate_tokens(answer),
            )

        # Deterministic grounded synthesis when running in zero-cost mock mode
        top_hit = hits[0]
        bullets = [
            f"- {h.chunk.text[:180].strip()} [{c.citation_id}]"
            for c, h in zip(citations[:2], hits[:2], strict=True)
        ]
        answer = (
            f"Based on {top_hit.chunk.source_name} [{citations[0].citation_id}]:\n"
            + "\n".join(bullets)
        )
        return answer, prompt_tokens, estimate_tokens(answer)

    async def answer(self, query: str) -> RagResponse:
        t0 = time.perf_counter()
        hits, embed_tokens = await self._retrieve(query)
        relevant = [h for h in hits if h.score >= self.min_relevance_score]

        if not relevant:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            abstain_msg = (
                "I cannot answer this reliably from the indexed knowledge base "
                f"(no chunks met the relevance threshold of {self.min_relevance_score:.2f})."
            )
            cost = compute_query_cost(
                model=self.chat_model,
                embed_model=self.embedder.model_name,
                prompt_tokens=estimate_tokens(query),
                completion_tokens=estimate_tokens(abstain_msg),
                embedding_tokens=embed_tokens,
            )
            self.telemetry.record(grounded=False, abstained=True, cost=cost, latency_ms=latency_ms)
            return RagResponse(
                query=query,
                answer=abstain_msg,
                grounded=False,
                abstained=True,
                citations=[],
                cost=cost,
                latency_ms=latency_ms,
            )

        citations = self._build_citations(relevant)
        answer_text, prompt_tokens, completion_tokens = await self._synthesize_answer(
            query, relevant, citations
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        cost = compute_query_cost(
            model=self.chat_model,
            embed_model=self.embedder.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embed_tokens,
        )
        self.telemetry.record(grounded=True, abstained=False, cost=cost, latency_ms=latency_ms)
        return RagResponse(
            query=query,
            answer=answer_text,
            grounded=True,
            abstained=False,
            citations=citations,
            cost=cost,
            latency_ms=latency_ms,
        )

    async def stream_answer(self, query: str) -> AsyncIterator[str]:
        """Yield SSE events (`token`, `citations`, `cost`, `done`) for real-time UI streaming."""
        resp = await self.answer(query)
        words = resp.answer.split(" ")
        for idx, word in enumerate(words):
            token = word if idx == 0 else f" {word}"
            yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
            await asyncio.sleep(0.005)
        yield (
            "event: metadata\ndata: "
            + json.dumps(
                {
                    "grounded": resp.grounded,
                    "abstained": resp.abstained,
                    "citations": [c.model_dump() for c in resp.citations],
                    "cost": resp.cost.model_dump(),
                    "latency_ms": resp.latency_ms,
                }
            )
            + "\n\n"
        )
        yield "event: done\ndata: {}\n\n"

    def get_metrics(self) -> RagMetrics:
        return self.telemetry.snapshot()
