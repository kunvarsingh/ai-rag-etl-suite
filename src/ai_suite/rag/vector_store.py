from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from ai_suite.rag.models import DocumentChunk


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


class VectorStore(Protocol):
    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None: ...
    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]: ...
    def count(self) -> int: ...


class QdrantVectorStore:
    """
    Production vector database store powered by Qdrant.
    Supports zero-infra `:memory:` / local disk mode OR remote Qdrant cluster via `url`.
    """

    def __init__(
        self,
        *,
        collection_name: str = "company_knowledge",
        dimension: int = 384,
        url: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.dimension = dimension
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "doc_id": chunk.doc_id,
                    "source_name": chunk.source_name,
                    "source_type": chunk.source_type,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
        )
        out: list[RetrievedChunk] = []
        for hit in response.points:
            payload: dict[str, Any] = hit.payload or {}
            chunk = DocumentChunk(
                chunk_id=str(hit.id),
                doc_id=str(payload.get("doc_id", "")),
                source_name=str(payload.get("source_name", "")),
                source_type=str(payload.get("source_type", "text")),
                text=str(payload.get("text", "")),
                chunk_index=int(payload.get("chunk_index", 0)),
                metadata=dict(payload.get("metadata") or {}),
            )
            out.append(RetrievedChunk(chunk=chunk, score=float(hit.score)))
        return out

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection_name).count)


class PgVectorStore:
    """
    PostgreSQL + pgvector adapter using cosine distance (`<=>`) and HNSW indexing.
    Activated when `VECTOR_STORE_DRIVER=pgvector`.
    """

    def __init__(self, dsn: str, dimension: int = 1536, table_name: str = "rag_chunks") -> None:
        import psycopg  # lazy import so zero-infra mode requires no postgres binary

        self._psycopg = psycopg
        self.dsn = dsn
        self.dimension = dimension
        self.table_name = table_name
        self._init_schema()

    def _init_schema(self) -> None:
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    chunk_index INT NOT NULL,
                    text TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({self.dimension}) NOT NULL
                )
                """
            )
            conn.commit()

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        import json

        with self._psycopg.connect(self.dsn) as conn:
            for chunk, vec in zip(chunks, vectors, strict=True):
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                conn.execute(
                    f"""
                    INSERT INTO {self.table_name}
                        (chunk_id, doc_id, source_name, source_type, chunk_index, text, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.source_name,
                        chunk.source_type,
                        chunk.chunk_index,
                        chunk.text,
                        json.dumps(chunk.metadata),
                        vec_literal,
                    ),
                )
            conn.commit()

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_vector) + "]"
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute(
                f"""
                SELECT chunk_id, doc_id, source_name, source_type, chunk_index, text, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM {self.table_name}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_literal, vec_literal, top_k),
            ).fetchall()
        return [
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    source_name=r[2],
                    source_type=r[3],
                    chunk_index=r[4],
                    text=r[5],
                    metadata=dict(r[6] or {}),
                ),
                score=float(r[7]),
            )
            for r in rows
        ]

    def count(self) -> int:
        with self._psycopg.connect(self.dsn) as conn:
            row = conn.execute(f"SELECT COUNT(*) FROM {self.table_name}").fetchone()
            return int(row[0]) if row else 0
