from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .embeddings import Embedder, cosine, tokenize
from .models import Fact, RetrievedFact

MODES = ("keyword", "vector", "hybrid", "hybrid_no_temporal")


@dataclass(frozen=True)
class _Hit:
    fact: Fact
    score: float


def _bm25(facts: list[Fact], query: str, k1: float = 1.5, b: float = 0.75) -> list[_Hit]:
    docs = {fact.fact_id: tokenize(fact.index_text) for fact in facts}
    if not docs:
        return []
    lengths = {fid: len(tokens) for fid, tokens in docs.items()}
    avg = sum(lengths.values()) / len(lengths)
    tfs = {fid: Counter(tokens) for fid, tokens in docs.items()}
    df: Counter[str] = Counter()
    for tokens in docs.values():
        df.update(set(tokens))
    total = len(docs)
    idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    query_tokens = tokenize(query)
    hits: list[_Hit] = []
    for fact in facts:
        fid = fact.fact_id
        score = 0.0
        for token in query_tokens:
            tf = tfs[fid].get(token, 0)
            if not tf:
                continue
            denom = tf + k1 * (1 - b + b * lengths[fid] / (avg or 1))
            score += idf.get(token, 0.0) * (tf * (k1 + 1) / denom)
        if score > 0:
            hits.append(_Hit(fact, score))
    return sorted(hits, key=lambda h: h.score, reverse=True)


def _vector(
    facts: list[Fact], query_vector: tuple[float, ...]
) -> list[_Hit]:
    hits = [
        _Hit(fact, cosine(query_vector, fact.embedding))
        for fact in facts
        if fact.embedding
    ]
    hits = [hit for hit in hits if hit.score > 0]
    return sorted(hits, key=lambda h: h.score, reverse=True)


def rrf(lists: list[list[_Hit]], k: int = 60) -> list[_Hit]:
    fused: dict[int, float] = defaultdict(float)
    by_id: dict[int, Fact] = {}
    for ranked in lists:
        for rank, hit in enumerate(ranked, start=1):
            fused[hit.fact.fact_id] += 1.0 / (k + rank)
            by_id[hit.fact.fact_id] = hit.fact
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return [_Hit(by_id[fid], score) for fid, score in ordered]


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) + text.count(" ") // 4)


class FactRetriever:
    """Hybrid keyword + vector retrieval over facts with a token budget.

    Facts are already filtered by owner and validity before they arrive here;
    retrieval only ranks. The token budget is the context window contract: the
    top-ranked facts are packed until the budget is exhausted.
    """

    def __init__(self, embedder: Embedder, budget_tokens: int = 160):
        self.embedder = embedder
        self.budget_tokens = budget_tokens

    def retrieve(
        self,
        facts: list[Fact],
        query: str,
        mode: str = "hybrid",
        budget_tokens: int | None = None,
    ) -> list[RetrievedFact]:
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        budget = self.budget_tokens if budget_tokens is None else budget_tokens
        query_vector = self.embedder.embed(query)
        keyword_hits = _bm25(facts, query) if mode in ("keyword", "hybrid", "hybrid_no_temporal") else []
        vector_hits = _vector(facts, query_vector) if mode in ("vector", "hybrid", "hybrid_no_temporal") else []
        if mode == "keyword":
            ranked = keyword_hits
        elif mode == "vector":
            ranked = vector_hits
        else:
            ranked = rrf([keyword_hits, vector_hits])

        keyword_rank = {hit.fact.fact_id: i for i, hit in enumerate(keyword_hits, 1)}
        vector_rank = {hit.fact.fact_id: i for i, hit in enumerate(vector_hits, 1)}
        packed: list[RetrievedFact] = []
        used = 0
        for hit in ranked:
            cost = estimate_tokens(hit.fact.index_text)
            if packed and used + cost > budget:
                break
            used += cost
            packed.append(
                RetrievedFact(
                    fact=hit.fact,
                    score=round(hit.score, 6),
                    keyword_rank=keyword_rank.get(hit.fact.fact_id),
                    vector_rank=vector_rank.get(hit.fact.fact_id),
                )
            )
        return packed
