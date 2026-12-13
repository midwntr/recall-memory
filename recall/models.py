from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum

ISO = "%Y-%m-%dT%H:%M:%SZ"

SUBJECT_ALIASES = {
    "name": "name called",
    "location": "location live lives living moved staying city address where",
    "job": "job work role profession",
    "employer": "employer company works workplace",
    "allergy": "allergy allergic",
    "diet": "diet dietary food eat",
    "pet": "pet animal",
    "timezone": "timezone time",
    "phone": "phone number",
    "email": "email address",
}


class FactStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


def to_iso(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime(ISO)


def parse_iso(text: str) -> datetime:
    if text.endswith("Z"):
        return datetime.strptime(text, ISO).replace(tzinfo=timezone.utc)
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def shift(text: str, **delta: float) -> str:
    return to_iso(parse_iso(text) + timedelta(**delta))


@dataclass(frozen=True)
class Message:
    message_id: int
    user_id: str
    session_id: str
    sent_at: str
    text: str


@dataclass(frozen=True)
class Fact:
    fact_id: int
    user_id: str
    subject: str
    value: str
    source_message_id: int
    source_text: str
    valid_from: str
    valid_to: str | None
    status: FactStatus
    is_temporary: bool = False
    embedding: tuple[float, ...] = field(default=(), repr=False)

    def valid_at(self, at_time: str) -> bool:
        if self.valid_from > at_time:
            return False
        return self.valid_to is None or at_time < self.valid_to

    @property
    def index_text(self) -> str:
        aliases = SUBJECT_ALIASES.get(self.subject, "")
        return f"{self.subject} ({aliases}): {self.value}. {self.source_text}"


@dataclass(frozen=True)
class ExtractionDecision:
    action: str  # add | update | ignore | delete
    subject: str
    value: str = ""
    is_temporary: bool = False
    valid_to: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class IngestResult:
    message_id: int
    decisions: tuple[ExtractionDecision, ...]
    applied: tuple[dict, ...]


@dataclass(frozen=True)
class RetrievedFact:
    fact: Fact
    score: float
    keyword_rank: int | None = None
    vector_rank: int | None = None


@dataclass(frozen=True)
class SearchResult:
    user_id: str
    query: str
    at_time: str
    facts: tuple[RetrievedFact, ...]
    context: str
    tokens: int


@dataclass(frozen=True)
class Answer:
    text: str
    facts: tuple[Fact, ...]
    unknown: bool
    tokens: int
