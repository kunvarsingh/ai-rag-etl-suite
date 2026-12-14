import re

from ai_suite.rag.engine import RagAssistant
from ai_suite.rag.models import EvalCase, EvalCaseResult, EvalReport

CITATION_TAG_RE = re.compile(r"\[C\d+\]")


def build_default_eval_corpus() -> list[tuple[str, str, bytes]]:
    """Sample enterprise docs (Notion JSON, CSV, Markdown) for automated RAG accuracy eval."""
    handbook = (
        b"# Acme Enterprise Security & SLA Handbook\n"
        b"Enterprise customers receive a 99.95% uptime SLA backed by multi-region failover. "
        b"All customer data is encrypted at rest with AES-256 and in transit via TLS 1.3. "
        b"SOC 2 Type II audit reports are published every October and shared under NDA.\n"
        b"Refund requests within 30 days of annual renewal are approved by Finance Ops within 48 hours."
    )

    pricing_csv = (
        b"tier,monthly_usd,included_seats,overage_per_1k_queries_usd,support_sla\n"
        b"Starter,49,5,0.80,Email 24h\n"
        b"Growth,199,25,0.40,Slack 4h\n"
        b"Enterprise,999,250,0.15,Dedicated TAM 15m\n"
    )

    notion_onboarding = (
        b'{"title": "Engineering Incident Runbook", "blocks": ['
        b'{"text": "Severity-1 production outages trigger PagerDuty escalation within 5 minutes."},'
        b'{"text": "Post-mortems must be filed in Notion within 48 hours of resolution with root-cause action items."}'
        b"]}"
    )

    return [
        ("doc_sla", "sla-handbook.md", handbook),
        ("doc_pricing", "pricing-tiers.csv", pricing_csv),
        ("doc_runbook", "incident-runbook.json", notion_onboarding),
    ]


def build_default_eval_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="eval_sla_uptime",
            question="What uptime SLA and encryption standard do Enterprise customers receive?",
            expected_doc_id="doc_sla",
            expected_keywords=["99.95%", "aes-256", "tls 1.3"],
        ),
        EvalCase(
            case_id="eval_pricing_growth",
            question="How much does the Growth tier cost monthly and how many seats are included?",
            expected_doc_id="doc_pricing",
            expected_keywords=["199", "25", "growth"],
        ),
        EvalCase(
            case_id="eval_incident_pagerduty",
            question="How quickly do Severity-1 outages trigger PagerDuty escalation and when are post-mortems due?",
            expected_doc_id="doc_runbook",
            expected_keywords=["5 minutes", "48 hours", "pagerduty"],
        ),
        EvalCase(
            case_id="eval_hallucination_guard_1",
            question="What is the CEO's favorite sushi restaurant in Tokyo?",
            should_abstain=True,
        ),
        EvalCase(
            case_id="eval_hallucination_guard_2",
            question="What quantum cryptography algorithm does our Mars rover telemetry use?",
            should_abstain=True,
        ),
    ]


async def run_rag_evaluation(
    assistant: RagAssistant | None = None,
    cases: list[EvalCase] | None = None,
) -> EvalReport:
    rag = assistant or RagAssistant()
    if rag.vector_store.count() == 0:
        for doc_id, filename, raw in build_default_eval_corpus():
            await rag.ingest_document(raw, filename, doc_id=doc_id)

    eval_cases = cases or build_default_eval_cases()
    results: list[EvalCaseResult] = []

    for case in eval_cases:
        resp = await rag.answer(case.question)

        if case.should_abstain:
            abstention_ok = resp.abstained and not resp.grounded and len(resp.citations) == 0
            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    question=case.question,
                    retrieval_hit=abstention_ok,
                    keyword_recall=1.0 if abstention_ok else 0.0,
                    citation_valid=abstention_ok,
                    abstention_correct=abstention_ok,
                    passed=abstention_ok,
                    cost_usd=resp.cost.cost_usd,
                    latency_ms=resp.latency_ms,
                )
            )
            continue

        cited_doc_ids = {c.doc_id for c in resp.citations}
        retrieval_hit = (
            case.expected_doc_id in cited_doc_ids if case.expected_doc_id else len(resp.citations) > 0
        )

        combined_evidence = (
            resp.answer + " " + " ".join(c.excerpt for c in resp.citations)
        ).lower()
        matched_kw = sum(1 for kw in case.expected_keywords if kw.lower() in combined_evidence)
        kw_recall = matched_kw / len(case.expected_keywords) if case.expected_keywords else 1.0

        cited_tags = set(CITATION_TAG_RE.findall(resp.answer))
        valid_ids = {f"[{c.citation_id}]" for c in resp.citations}
        citation_valid = bool(cited_tags) and cited_tags.issubset(valid_ids)
        abstention_ok = not resp.abstained

        passed = retrieval_hit and kw_recall >= 0.66 and citation_valid and abstention_ok
        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                question=case.question,
                retrieval_hit=retrieval_hit,
                keyword_recall=round(kw_recall, 4),
                citation_valid=citation_valid,
                abstention_correct=abstention_ok,
                passed=passed,
                cost_usd=resp.cost.cost_usd,
                latency_ms=resp.latency_ms,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    abstain_cases = [c for c in eval_cases if c.should_abstain]
    abstain_results = [r for c, r in zip(eval_cases, results, strict=True) if c.should_abstain]
    hallucinations = sum(1 for r in abstain_results if not r.abstention_correct)

    return EvalReport(
        total_cases=total,
        passed_cases=passed_count,
        retrieval_hit_rate=round(sum(1 for r in results if r.retrieval_hit) / total, 4),
        avg_keyword_recall=round(sum(r.keyword_recall for r in results) / total, 4),
        citation_precision=round(sum(1 for r in results if r.citation_valid) / total, 4),
        abstention_accuracy=round(
            sum(1 for r in abstain_results if r.abstention_correct) / max(1, len(abstain_cases)),
            4,
        ),
        hallucination_rate=round(hallucinations / max(1, len(abstain_cases)), 4),
        total_cost_usd=round(sum(r.cost_usd for r in results), 8),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2),
        results=results,
    )
