from __future__ import annotations

import json
import math
import os
import re
import urllib.request
import zlib
from collections import defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "been", "before", "being", "between", "by", "can", "could", "did",
    "do", "does", "during", "for", "from", "had", "has", "have", "how", "i",
    "if", "in", "into", "is", "it", "its", "me", "more", "most", "my", "no",
    "not", "of", "on", "or", "our", "over", "should", "some", "than", "that",
    "the", "their", "then", "these", "they", "this", "those", "to", "under",
    "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
}


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def _features(tokens: list[str]) -> list[str]:
    bigrams = [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]
    return tokens + bigrams


class Embedder:
    """Embedding interface. The default is a deterministic local mock."""

    name = "hashed-embedding-v1"
    dimensions = 384

    def embed(self, text: str) -> tuple[float, ...]:
        raise NotImplementedError


class HashedEmbedder(Embedder):
    """Deterministic hashed bag-of-words/bigrams.

    This is a clearly labelled local mock: same input, same vector, no network,
    no API key. It is the default so tests and evals run offline. Swap in
    OpenAIEmbedder (RECALL_EMBEDDING_BASE_URL) for a real model.
    """

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions
        self.name = f"hashed-embedding-v1-{dimensions}d"

    def embed(self, text: str) -> tuple[float, ...]:
        vector: dict[int, float] = defaultdict(float)
        for feature in _features(tokenize(text)):
            vector[zlib.crc32(feature.encode("utf-8")) % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector.values()))
        dense = [0.0] * self.dimensions
        if norm:
            for index, value in vector.items():
                dense[index] = value / norm
        return tuple(dense)


class OpenAIEmbedder(Embedder):
    """Optional OpenAI-compatible embeddings adapter, configured from env.

    RECALL_EMBEDDING_BASE_URL, RECALL_EMBEDDING_API_KEY, RECALL_EMBEDDING_MODEL.
    Never used by tests or evals; they must run offline.
    """

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.name = f"openai-embedding:{model}"

    def embed(self, text: str) -> tuple[float, ...]:
        body = json.dumps({"model": self.model, "input": text}).encode()
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=body,
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
        return tuple(payload["data"][0]["embedding"])


def default_embedder() -> Embedder:
    base_url = os.environ.get("RECALL_EMBEDDING_BASE_URL")
    if base_url:
        return OpenAIEmbedder(
            base_url,
            os.environ.get("RECALL_EMBEDDING_API_KEY", ""),
            os.environ.get("RECALL_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    return HashedEmbedder()


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right))
