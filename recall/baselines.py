from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder, cosine, tokenize
from .extract import RuleExtractor, question_subject
from .models import Message
from .retrieval import estimate_tokens
from .service import SUBJECT_LABEL, UNKNOWN_TEXT

_EXTRACTOR = RuleExtractor()


@dataclass(frozen=True)
class BaselineAnswer:
    text: str
    value: str | None
    tokens: int
    unknown: bool


def _answer(value: str | None, subject: str | None, tokens: int) -> BaselineAnswer:
    if value is None:
        return BaselineAnswer(UNKNOWN_TEXT, None, tokens, True)
    label = SUBJECT_LABEL.get(subject or "", subject or "fact")
    return BaselineAnswer(f"Your {label} is {value}.", value, tokens, False)


def _last_value(messages: list[Message], subject: str | None) -> str | None:
    found: str | None = None
    for message in messages:
        for decision in _EXTRACTOR.extract(message.text, message.sent_at):
            if decision.action == "add" and (
                subject is None or decision.subject == subject
            ):
                found = decision.value
    return found


def full_history_answer(
    messages: list[Message], question: str, at_time: str
) -> BaselineAnswer:
    """Baseline 1: feed the whole conversation, ignore time and deletions."""
    subject = question_subject(question)
    tokens = sum(estimate_tokens(m.text) for m in messages)
    return _answer(_last_value(messages, subject), subject, tokens)


def vector_only_answer(
    messages: list[Message],
    question: str,
    embedder: Embedder,
    at_time: str,
    top_k: int = 3,
) -> BaselineAnswer:
    """Baseline 2: embed every message, retrieve top-k, answer from the newest.

    It has no notion of updates, expiry or deletion: whatever text is most
    similar and most recent wins.
    """
    subject = question_subject(question)
    query_vector = embedder.embed(question)
    scored = sorted(
        ( (cosine(query_vector, embedder.embed(m.text)), m) for m in messages ),
        key=lambda item: item[0],
        reverse=True,
    )[:top_k]
    retrieved = sorted((m for _, m in scored), key=lambda m: m.sent_at)
    tokens = sum(estimate_tokens(m.text) for m in retrieved)
    return _answer(_last_value(retrieved, subject), subject, tokens)


def keyword_only_answer(
    messages: list[Message], question: str, at_time: str, top_k: int = 3
) -> BaselineAnswer:
    """Extra baseline: BM25-style overlap over raw messages, no time filter."""
    subject = question_subject(question)
    query = set(tokenize(question))
    scored = sorted(
        (
            (len(query & set(tokenize(m.text))), m)
            for m in messages
        ),
        key=lambda item: (item[0], item[1].sent_at),
        reverse=True,
    )[:top_k]
    retrieved = sorted((m for _, m in scored), key=lambda m: m.sent_at)
    tokens = sum(estimate_tokens(m.text) for m in retrieved)
    return _answer(_last_value(retrieved, subject), subject, tokens)
