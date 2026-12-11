"""Text embeddings.

`FastEmbedEmbedder` runs BAAI/bge-small-en-v1.5 locally through ONNX Runtime
(384 dimensions, ~70 MB, CPU only). `HashEmbedder` is a deterministic
bag-of-words hashing embedder with no model download, used by tests and CI.

Both return L2-normalised vectors, so cosine similarity == dot product.
"""

import asyncio
import hashlib
import math
import re
from typing import Protocol

from app.config import Settings


class Embedder(Protocol):
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Feature hashing: each lowercase word adds +1/-1 to one of `dim` buckets."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dim: int, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding  # imported lazily: loads ONNX runtime

        self.dim = dim
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def _embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.passage_embed(texts, batch_size=32)]

    def _embed_query(self, text: str) -> list[float]:
        # query_embed adds the instruction prefix bge models expect for queries.
        vectors: list[list[float]] = [vec.tolist() for vec in self._model.query_embed(text)]
        return vectors[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Model inference is CPU-bound: run it off the event loop.
        return await asyncio.to_thread(self._embed_passages, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query, text)


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hash":
        return HashEmbedder(settings.embedding_dim)
    cache_dir = str(settings.data_dir / "models")
    return FastEmbedEmbedder(settings.embedding_model, settings.embedding_dim, cache_dir)
