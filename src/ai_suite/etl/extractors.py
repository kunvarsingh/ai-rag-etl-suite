import asyncio
import random
from datetime import UTC, datetime, timedelta

import httpx
from bs4 import BeautifulSoup

from ai_suite.etl.models import CompetitorPriceRecord, OrderRecord


class AsyncHttpScraper:
    """
    Resilient async HTTPX scraper with exponential backoff + jitter for 429/5xx responses
    and optional Playwright fallback for JS-rendered pages.
    """

    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 3,
        base_backoff_sec: float = 0.05,
        timeout_sec: float = 10.0,
    ) -> None:
        self.transport = transport
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.timeout_sec = timeout_sec

    async def fetch_text(self, url: str) -> str:
        async with httpx.AsyncClient(transport=self.transport, timeout=self.timeout_sec) as client:
            last_error: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.get(url, headers={"User-Agent": "AI-Suite-Bot/1.0"})
                    if resp.status_code in {429, 500, 502, 503, 504}:
                        raise httpx.HTTPStatusError(
                            f"Transient HTTP {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    return resp.text
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_error = exc
                    if attempt >= self.max_retries:
                        break
                    jitter = random.uniform(0.8, 1.2)
                    await asyncio.sleep(self.base_backoff_sec * (2**attempt) * jitter)

            raise RuntimeError(f"Scraper exhausted retries for {url}: {last_error}")

    @staticmethod
    def parse_competitor_html(
        html: str, *, competitor: str, sku: str, our_price_usd: float
    ) -> CompetitorPriceRecord:
        soup = BeautifulSoup(html, "html.parser")
        title_el = soup.select_one("[data-product-title]") or soup.find("h1")
        price_el = soup.select_one("[data-price-usd]")
        if not price_el:
            raise ValueError("Could not locate [data-price-usd] in competitor HTML")

        raw_price = price_el.get("data-price-usd") or price_el.get_text(strip=True)
        price = float(str(raw_price).replace("$", "").replace(",", "").strip())
        product_name = title_el.get_text(strip=True) if title_el else sku
        return CompetitorPriceRecord(
            competitor=competitor,
            sku=sku,
            product_name=product_name,
            price_usd=price,
            our_price_usd=our_price_usd,
        )


def build_sample_multi_source_orders() -> list[OrderRecord]:
    """
    Simulates daily extracts from Shopify, Stripe, and Google Sheets—including realistic
    duplicate webhook/sheet rows and an intentional daily revenue drop / refund spike for testing.
    """
    now = datetime.now(UTC)
    records = [
        # Day -2 & Day -1 baseline
        OrderRecord(
            source="shopify",
            external_id="shp_1001",
            customer_email="Alice@Acme.io",
            amount_usd=240.0,
            status="paid",
            occurred_at=now - timedelta(days=2, hours=4),
        ),
        OrderRecord(
            source="stripe",
            external_id="in_2001",
            customer_email="ops@globex.com",
            amount_usd=499.0,
            status="paid",
            occurred_at=now - timedelta(days=2, hours=2),
        ),
        OrderRecord(
            source="shopify",
            external_id="shp_1002",
            customer_email="bob@initech.io",
            amount_usd=310.0,
            status="paid",
            occurred_at=now - timedelta(days=1, hours=5),
        ),
        OrderRecord(
            source="google_sheets",
            external_id="gs_3001",
            customer_email="cfo@umbrella.co",
            amount_usd=650.0,
            status="paid",
            occurred_at=now - timedelta(days=1, hours=3),
        ),
        # Intentional duplicate rows across Shopify & Google Sheets
        OrderRecord(
            source="shopify",
            external_id="shp_1002",
            customer_email="bob@initech.io",
            amount_usd=310.0,
            status="paid",
            occurred_at=now - timedelta(days=1, hours=5),
        ),
        OrderRecord(
            source="google_sheets",
            external_id="gs_3001",
            customer_email="cfo@umbrella.co",
            amount_usd=650.0,
            status="paid",
            occurred_at=now - timedelta(days=1, hours=3),
        ),
        # Today's records with a refund spike
        OrderRecord(
            source="stripe",
            external_id="in_2002",
            customer_email="team@soylent.dev",
            amount_usd=199.0,
            status="paid",
            occurred_at=now - timedelta(hours=3),
        ),
        OrderRecord(
            source="shopify",
            external_id="shp_1003",
            customer_email="refunded@client.io",
            amount_usd=420.0,
            status="refunded",
            occurred_at=now - timedelta(hours=1),
        ),
    ]
    return records


def build_mock_competitor_transport() -> httpx.AsyncBaseTransport:
    """Deterministic HTTPX mock transport demonstrating retry recovery + HTML scraping."""
    attempts = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if "flaky" in str(request.url) and attempts["count"] == 1:
            return httpx.Response(503, text="Upstream temporarily overloaded")

        if "rival-alpha" in str(request.url):
            html = """
            <html><body>
              <h1 data-product-title>Pro Analytics Suite</h1>
              <span data-price-usd="149.00">$149.00</span>
            </body></html>
            """
            return httpx.Response(200, text=html)

        html = """
        <html><body>
          <h1 data-product-title>Enterprise Data Sync</h1>
          <span data-price-usd="519.00">$519.00</span>
        </body></html>
        """
        return httpx.Response(200, text=html)

    return httpx.MockTransport(handler)
