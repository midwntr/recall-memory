from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .baselines import (
    BaselineAnswer,
    full_history_answer,
    keyword_only_answer,
    vector_only_answer,
)
from .embeddings import HashedEmbedder
from .models import Message
from .service import UNKNOWN_TEXT, MemoryService
from .store import SQLiteStore

UNKNOWN_MARK = "i don't know"


@dataclass(frozen=True)
class Question:
    id: str
    persona: str
    user: str
    split: str
    type: str
    query: str
    at_time: str
    expected: str | None
    forbidden: tuple[str, ...]


@dataclass(frozen=True)
class Outcome:
    system: str
    question_id: str
    type: str
    text: str
    tokens: int
    latency_ms: float
    correct: bool
    outdated: bool
    invented: bool
    leak: bool
    unknown_question: bool


def load_personas(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_questions(path: str | Path) -> list[Question]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Question(
            id=item["id"],
            persona=item["persona"],
            user=item["user"],
            split=item["split"],
            type=item["type"],
            query=item["query"],
            at_time=item["at_time"],
            expected=item.get("expected"),
            forbidden=tuple(item.get("forbidden", ())),
        )
        for item in raw
    ]


def persona_messages(persona: dict) -> list[Message]:
    messages: list[Message] = []
    for index, session in enumerate(persona["sessions"]):
        for offset, message in enumerate(session["messages"]):
            messages.append(
                Message(
                    message_id=index * 1000 + offset,
                    user_id=persona["user"],
                    session_id=session["session_id"],
                    sent_at=message["sent_at"],
                    text=message["text"],
                )
            )
    messages.sort(key=lambda m: (m.sent_at, m.message_id))
    return messages


def build_memory(persona: dict) -> MemoryService:
    service = MemoryService(SQLiteStore())
    for message in persona_messages(persona):
        service.ingest(
            persona["user"], message.text, message.sent_at, message.session_id
        )
    return service


def score(question: Question, text: str, all_values: list[str]) -> dict:
    lowered = text.lower()
    unknown = UNKNOWN_MARK in lowered
    expected = question.expected
    correct = unknown if expected is None else expected.lower() in lowered
    outdated = any(value.lower() in lowered for value in question.forbidden)
    leak = question.type == "deletion" and outdated
    known = any(value.lower() in lowered for value in all_values)
    invented = (expected is None and not unknown) or (not unknown and not known)
    return {
        "correct": correct,
        "outdated": outdated,
        "invented": invented,
        "leak": leak,
    }


def _run_memory(
    system: str,
    service: MemoryService,
    persona: dict,
    question: Question,
    mode: str,
    budget: int,
) -> Outcome:
    start = time.perf_counter()
    answer = service.answer(
        persona["user"], question.query, question.at_time, mode=mode,
        budget_tokens=budget,
    )
    latency = (time.perf_counter() - start) * 1000
    result = score(question, answer.text, persona["all_values"])
    return Outcome(system, question.id, question.type, answer.text, answer.tokens,
                   round(latency, 3), unknown_question=question.expected is None,
                   **result)


def _run_baseline(
    system: str, answer: BaselineAnswer, question: Question, persona: dict, latency: float
) -> Outcome:
    result = score(question, answer.text, persona["all_values"])
    return Outcome(system, question.id, question.type, answer.text, answer.tokens,
                   round(latency, 3), unknown_question=question.expected is None,
                   **result)


def run(
    personas: list[dict],
    questions: list[Question],
    split: str = "test",
    budget: int = 64,
    include_ablations: bool = False,
) -> dict[str, list[Outcome]]:
    selected = [q for q in questions if q.split == split]
    by_user = {p["user"]: p for p in personas}
    embedder = HashedEmbedder()

    services: dict[str, MemoryService] = {}
    modes = ["hybrid"]
    if include_ablations:
        modes = ["keyword", "vector", "hybrid", "hybrid_no_temporal"]
    for persona in personas:
        if any(q.user == persona["user"] for q in selected):
            services[persona["user"]] = build_memory(persona)

    outcomes: dict[str, list[Outcome]] = {}

    def add(outcome: Outcome) -> None:
        outcomes.setdefault(outcome.system, []).append(outcome)

    for question in selected:
        persona = by_user[question.user]
        for mode in modes:
            system = f"recall_{mode}" if include_ablations else "recall_hybrid"
            add(_run_memory(system, services[question.user], persona, question, mode, budget))

        messages = persona_messages(persona)

        start = time.perf_counter()
        full = full_history_answer(messages, question.query, question.at_time)
        add(_run_baseline("baseline_full_history", full, question, persona,
                          (time.perf_counter() - start) * 1000))

        start = time.perf_counter()
        vector = vector_only_answer(messages, question.query, embedder, question.at_time)
        add(_run_baseline("baseline_vector", vector, question, persona,
                          (time.perf_counter() - start) * 1000))

        start = time.perf_counter()
        keyword = keyword_only_answer(messages, question.query, question.at_time)
        add(_run_baseline("baseline_keyword", keyword, question, persona,
                          (time.perf_counter() - start) * 1000))
    return outcomes


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def summarize(outcomes: list[Outcome]) -> dict:
    answerable = [o for o in outcomes if not o.unknown_question]
    unknown = [o for o in outcomes if o.unknown_question]
    return {
        "questions": len(outcomes),
        "current_fact_accuracy": _mean([float(o.correct) for o in answerable]),
        "unknown_accuracy": _mean([float(o.correct) for o in unknown]),
        "outdated_answer_rate": _mean([float(o.outdated) for o in outcomes]),
        "invented_fact_rate": _mean([float(o.invented) for o in outcomes]),
        "leaks_after_deletion": sum(int(o.leak) for o in outcomes),
        "mean_context_tokens": _mean([float(o.tokens) for o in outcomes]),
        "mean_latency_ms": _mean([o.latency_ms for o in outcomes]),
    }


def per_type(outcomes: list[Outcome]) -> dict:
    grouped: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        grouped.setdefault(outcome.type, []).append(outcome)
    return {
        qtype: {
            "n": len(items),
            "correct": sum(int(o.correct) for o in items),
            "outdated": sum(int(o.outdated) for o in items),
            "leaks": sum(int(o.leak) for o in items),
        }
        for qtype, items in sorted(grouped.items())
    }


def report(outcomes: dict[str, list[Outcome]]) -> dict:
    return {
        "systems": {name: summarize(items) for name, items in outcomes.items()},
        "per_type": {name: per_type(items) for name, items in outcomes.items()},
    }


def markdown_table(report_data: dict) -> str:
    rows = [
        "| system | questions | current-fact acc | outdated rate | invented rate | leaks | mean tokens | mean ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, metrics in report_data["systems"].items():
        rows.append(
            f"| {name} | {metrics['questions']} | "
            f"{metrics['current_fact_accuracy']:.3f} | "
            f"{metrics['outdated_answer_rate']:.3f} | "
            f"{metrics['invented_fact_rate']:.3f} | "
            f"{metrics['leaks_after_deletion']} | "
            f"{metrics['mean_context_tokens']:.1f} | "
            f"{metrics['mean_latency_ms']:.3f} |"
        )
    return "\n".join(rows)
