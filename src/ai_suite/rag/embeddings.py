import hashlib
import math
import re
from typing import Protocol

from openai import AsyncOpenAI

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "how", "in", "is", "it", "many", "much", "of", "on", "or",
        "our", "the", "this", "to", "what", "when", "where", "which", "who",
    }
)
LOCAL_EMBED_DIM = 384


class EmbeddingProvider(Protocol):
    model_name: str
    dimension: int

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class LocalHashEmbeddingProvider:
    """
    Zero-cost deterministic signed feature-hashing embedder (unigrams + bigrams).
    Enables fast, reproducible semantic/lexical vector indexing without external API keys.
    """

    model_name = "local-hash-384"
    dimension = LOCAL_EMBED_DIM

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        raw_tokens = TOKEN_RE.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in STOPWORDS] or raw_tokens
        if not tokens:
            vec[0] = 1.0
            return vec

        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.25 if "_" in feat else 1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OpenAIEmbeddingProvider:
    """Production OpenAI async embedding client."""

    dimension = 1536

    def __init__(self, api_key: str, model_name: str = "text-embedding-3-small") -> None:
        self.client = AsyncOpenAI(api_key=api_key)
        self.model_name = model_name

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self.client.embeddings.create(model=self.model_name, input=texts)
        return [item.embedding for item in resp.data]
