from __future__ import annotations

from .embeddings import Embedder, default_embedder
from .extract import RuleExtractor, question_subject
from .models import (
    Answer,
    ExtractionDecision,
    Fact,
    FactStatus,
    IngestResult,
    SearchResult,
)
from .retrieval import FactRetriever, estimate_tokens
from .store import Store

UNKNOWN_TEXT = "I don't know based on what I remember."

SUBJECT_LABEL = {
    "name": "name",
    "location": "location",
    "job": "job",
    "employer": "employer",
    "allergy": "allergy",
    "diet": "dietary preference",
    "pet": "pet",
    "timezone": "timezone",
    "phone": "phone",
    "email": "email",
}


def _normal(value: str) -> str:
    return " ".join(value.lower().split())


class MemoryService:
    def __init__(
        self,
        store: Store,
        extractor: RuleExtractor | None = None,
        embedder: Embedder | None = None,
        retriever: FactRetriever | None = None,
    ):
        self.store = store
        self.extractor = extractor or RuleExtractor()
        self.embedder = embedder or default_embedder()
        self.retriever = retriever or FactRetriever(self.embedder)

    # -- ingest ----------------------------------------------------------
    def ingest(
        self,
        user_id: str,
        text: str,
        sent_at: str,
        session_id: str = "default",
    ) -> IngestResult:
        message = self.store.add_message(user_id, session_id, sent_at, text)
        decisions = tuple(self.extractor.extract(text, sent_at))
        applied = tuple(
            self._apply(user_id, message.message_id, decision, sent_at)
            for decision in decisions
        )
        return IngestResult(message.message_id, decisions, applied)

    def _apply(
        self,
        user_id: str,
        message_id: int,
        decision: ExtractionDecision,
        sent_at: str,
    ) -> dict:
        if decision.action == "delete":
            if decision.subject == "*":
                subjects = {
                    fact.subject
                    for fact in self.store.facts_for(user_id, at_time=sent_at)
                }
            else:
                subjects = {decision.subject}
            removed = sum(
                self.store.delete_facts(user_id, subject, sent_at)
                for subject in subjects
            )
            return {"action": "delete", "subjects": sorted(subjects), "removed": removed}

        current = [
            fact
            for fact in self.store.facts_for(
                user_id, subject=decision.subject, at_time=sent_at
            )
            if fact.status == FactStatus.ACTIVE
        ]
        same = [
            fact
            for fact in current
            if _normal(fact.value) == _normal(decision.value)
            and fact.is_temporary == decision.is_temporary
        ]
        if same:
            return {
                "action": "ignore",
                "subject": decision.subject,
                "value": decision.value,
                "reason": "value unchanged",
            }

        closed: list[int] = []
        for fact in current:
            if decision.is_temporary and not fact.is_temporary:
                continue
            if not decision.is_temporary and fact.is_temporary:
                continue
            if fact.valid_to is not None and fact.valid_to <= sent_at:
                continue
            self.store.close_fact(
                user_id, fact.fact_id, sent_at, FactStatus.SUPERSEDED.value
            )
            closed.append(fact.fact_id)

        fact = self.store.insert_fact(
            user_id=user_id,
            subject=decision.subject,
            value=decision.value,
            source_message_id=message_id,
            valid_from=sent_at,
            valid_to=decision.valid_to,
            is_temporary=decision.is_temporary,
            embedding=self.embedder.embed(f"{decision.subject}: {decision.value}"),
        )
        return {
            "action": "update" if closed else "add",
            "subject": decision.subject,
            "value": decision.value,
            "fact_id": fact.fact_id,
            "closed": closed,
            "temporary": decision.is_temporary,
            "valid_to": decision.valid_to,
        }

    # -- search ----------------------------------------------------------
    def search(
        self,
        user_id: str,
        query: str,
        at_time: str,
        mode: str = "hybrid",
        budget_tokens: int | None = None,
    ) -> SearchResult:
        cache_key = f"{mode}|{budget_tokens}|{at_time}|{query}"
        cached = self.store.cache_get(user_id, cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        if mode == "hybrid_no_temporal":
            facts = self.store.facts_for(user_id)
        else:
            facts = self.store.facts_for(user_id, at_time=at_time)
        packed = self.retriever.retrieve(
            facts, query, mode="hybrid" if mode == "hybrid_no_temporal" else mode,
            budget_tokens=budget_tokens,
        )
        lines = [f"- {hit.fact.subject}: {hit.fact.value}" for hit in packed]
        result = SearchResult(
            user_id=user_id,
            query=query,
            at_time=at_time,
            facts=tuple(packed),
            context="\n".join(lines),
            tokens=sum(estimate_tokens(hit.fact.index_text) for hit in packed),
        )
        self.store.cache_put(user_id, cache_key, result)
        return result

    # -- forget ----------------------------------------------------------
    def forget(self, user_id: str, subject: str, at_time: str) -> int:
        if subject == "*":
            subjects = {fact.subject for fact in self.store.facts_for(user_id, at_time=at_time)}
            return sum(self.store.delete_facts(user_id, s, at_time) for s in subjects)
        return self.store.delete_facts(user_id, subject, at_time)

    # -- export ----------------------------------------------------------
    def export(self, user_id: str) -> dict:
        return self.store.export(user_id)

    # -- answer ----------------------------------------------------------
    def answer(
        self,
        user_id: str,
        question: str,
        at_time: str,
        mode: str = "hybrid",
        budget_tokens: int | None = None,
    ) -> Answer:
        subject = question_subject(question)
        result = self.search(user_id, question, at_time, mode, budget_tokens)
        if subject is None:
            return Answer(UNKNOWN_TEXT, (), True, result.tokens)
        candidates: list[Fact] = [
            hit.fact for hit in result.facts if hit.fact.subject == subject
        ]
        if not candidates:
            return Answer(UNKNOWN_TEXT, (), True, result.tokens)

        asks_temporary = any(
            word in question.lower() for word in ("staying", "week of", "right now")
        )
        if asks_temporary:
            preferred = [f for f in candidates if f.is_temporary] or candidates
        else:
            preferred = [f for f in candidates if not f.is_temporary] or candidates
        best = max(preferred, key=lambda f: (f.valid_from, f.fact_id))
        label = SUBJECT_LABEL.get(best.subject, best.subject)
        text = f"Your {label} is {best.value}."
        return Answer(text, (best,), False, result.tokens)
