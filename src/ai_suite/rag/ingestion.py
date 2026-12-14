import csv
import io
import json
import uuid

from pypdf import PdfReader

from ai_suite.rag.models import DocumentChunk


def chunk_text(
    text: str,
    *,
    doc_id: str,
    source_name: str,
    source_type: str,
    chunk_size: int = 550,
    overlap: int = 100,
    base_metadata: dict[str, str | int | float] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping sentence-friendly chunks preserving provenance."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        slice_text = cleaned[start:end].strip()
        if slice_text:
            meta = dict(base_metadata or {})
            meta["char_start"] = start
            meta["char_end"] = end
            chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{idx}:{start}")),
                    doc_id=doc_id,
                    source_name=source_name,
                    source_type=source_type,
                    text=slice_text,
                    chunk_index=idx,
                    metadata=meta,
                )
            )
            idx += 1
        if end >= len(cleaned):
            break
        start += step
    return chunks


def parse_pdf_bytes(raw_bytes: bytes, doc_id: str, source_name: str) -> list[DocumentChunk]:
    reader = PdfReader(io.BytesIO(raw_bytes))
    chunks: list[DocumentChunk] = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_chunks = chunk_text(
            page_text,
            doc_id=doc_id,
            source_name=source_name,
            source_type="pdf",
            base_metadata={"page": page_num},
        )
        chunks.extend(page_chunks)
    return chunks


def parse_csv_bytes(raw_bytes: bytes, doc_id: str, source_name: str) -> list[DocumentChunk]:
    text_stream = io.StringIO(raw_bytes.decode("utf-8"))
    reader = csv.DictReader(text_stream)
    chunks: list[DocumentChunk] = []
    for row_idx, row in enumerate(reader, start=1):
        serialized = "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
        if not serialized.strip():
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:row:{row_idx}")),
                doc_id=doc_id,
                source_name=source_name,
                source_type="csv",
                text=serialized,
                chunk_index=row_idx - 1,
                metadata={"row": row_idx},
            )
        )
    return chunks


def parse_notion_or_markdown(raw_bytes: bytes, doc_id: str, source_name: str) -> list[DocumentChunk]:
    decoded = raw_bytes.decode("utf-8")
    if source_name.endswith(".json"):
        payload = json.loads(decoded)
        title = str(payload.get("title", source_name))
        blocks = payload.get("blocks", [])
        body = "\n".join(str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in blocks)
        return chunk_text(
            f"{title}\n{body}",
            doc_id=doc_id,
            source_name=source_name,
            source_type="notion",
            base_metadata={"notion_title": title},
        )

    return chunk_text(
        decoded,
        doc_id=doc_id,
        source_name=source_name,
        source_type="markdown" if source_name.endswith(".md") else "text",
    )


def ingest_bytes(raw_bytes: bytes, source_name: str, doc_id: str | None = None) -> list[DocumentChunk]:
    resolved_id = doc_id or f"doc_{uuid.uuid4().hex[:10]}"
    lower = source_name.lower()
    if lower.endswith(".pdf"):
        return parse_pdf_bytes(raw_bytes, resolved_id, source_name)
    if lower.endswith(".csv"):
        return parse_csv_bytes(raw_bytes, resolved_id, source_name)
    return parse_notion_or_markdown(raw_bytes, resolved_id, source_name)
