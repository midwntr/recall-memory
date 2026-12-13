from __future__ import annotations

import re
from datetime import timedelta

from .models import ExtractionDecision, parse_iso, shift

SUBJECTS = (
    "name", "location", "job", "employer", "allergy", "diet",
    "pet", "timezone", "phone", "email",
)

_SUBJECT_WORDS = {
    "name": "name",
    "location": "location", "city": "location", "address": "location",
    "where i live": "location", "home": "location",
    "job": "job", "work": "job", "role": "job", "title": "job",
    "employer": "employer", "company": "employer",
    "allergy": "allergy", "allergies": "allergy",
    "diet": "diet", "dietary": "diet", "food": "diet", "preference": "diet",
    "pet": "pet", "dog": "pet", "cat": "pet",
    "timezone": "timezone", "phone": "phone", "email": "email",
}

_FACT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("name", r"\bmy name is (?P<v>[^.,;!?]+)"),
    ("name", r"\bcall me (?P<v>[^.,;!?]+)"),
    ("email", r"\bmy email(?: address)? is (?P<v>[^.,;!?]+)"),
    ("phone", r"\bmy phone(?: number)? is (?P<v>[^.,;!?]+)"),
    ("timezone", r"\bmy timezone is (?P<v>[^.,;!?]+)"),
    ("timezone", r"\bi(?:'m| am) in the (?P<v>\w+) time ?zone"),
    ("allergy", r"\bi(?:'m| am) allergic to (?P<v>[^.,;!?]+)"),
    ("diet", r"\bi(?:'m| am) (?P<v>vegetarian|vegan|pescatarian|omnivore|gluten[- ]free)\b"),
    ("diet", r"\bmy diet is (?P<v>[^.,;!?]+)"),
    ("pet", r"\bmy pet is (?P<v>[^.,;!?]+)"),
    ("pet", r"\bi have an? (?P<v>dog|cat|rabbit|parrot|fish|hamster)\b"),
    ("job", r"\bi work as (?:a |an )?(?P<v>[^.,;!?]+)"),
    ("job", r"\bmy job is (?P<v>[^.,;!?]+)"),
    ("employer", r"\bi work at (?P<v>[^.,;!?]+)"),
    ("employer", r"\bi(?:'ve| have) joined (?P<v>[^.,;!?]+)"),
    ("location", r"\bi moved to (?P<v>[^.,;!?]+)"),
    ("location", r"\bi (?:still )?(?:live|am living) in (?P<v>[^.,;!?]+)"),
    ("location", r"\bi(?:'m| am) staying in (?P<v>[^.,;!?]+)"),
    ("location", r"\bi(?:'m| am) in (?P<v>[^.,;!?]+)"),
)

_DELETE_RE = re.compile(
    r"\b(?:forget|delete|remove|stop remembering)\b(?:\s+\w+){0,3}?\s+"
    r"(?P<s>my [\w ]+|that|everything)\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\bi (?:don't|do not|no longer) (?:live|work) (?:in|at|as) (?P<v>[^.,;!?]+)",
    re.IGNORECASE,
)

_TRAILING = re.compile(
    r"\s+(?:now|anymore|these days|currently|by the way|please|thanks|"
    r"this week|this month|for now|until [\w\- ]+)$",
    re.IGNORECASE,
)
_TEMPORAL_PHRASE = re.compile(
    r"(?:\s+(?:this week|this month|for a week|for two weeks|for now|"
    r"until \d{4}-\d{2}-\d{2}|today))+$",
    re.IGNORECASE,
)


def _clean(value: str) -> str:
    value = value.strip(" \t\"'")
    for _ in range(3):
        stripped = _TRAILING.sub("", value).strip()
        if stripped == value:
            break
        value = stripped
    return value


def _temporary_valid_to(text: str, valid_from: str) -> tuple[bool, str | None]:
    lowered = text.lower()
    until = re.search(r"until (\d{4}-\d{2}-\d{2})", lowered)
    if until:
        return True, until.group(1) + "T00:00:00Z"
    if "this week" in lowered or "for a week" in lowered:
        return True, shift(valid_from, days=7)
    if "this month" in lowered:
        return True, shift(valid_from, days=30)
    if "for two weeks" in lowered:
        return True, shift(valid_from, days=14)
    if "today" in lowered or "for now" in lowered:
        return True, shift(valid_from, days=1)
    if "temporarily" in lowered:
        return True, shift(valid_from, days=7)
    return False, None


def subject_from_text(text: str) -> str | None:
    lowered = text.lower()
    for word, subject in _SUBJECT_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return subject
    return None


class RuleExtractor:
    """Deterministic extraction of add/update/ignore/delete decisions.

    This is the default because it is inspectable and runs offline. The
    MemoryService applies the decisions, so an LLM extractor with the same
    `extract()` signature can replace it without touching storage.
    """

    name = "rule-extractor-v1"

    def extract(self, text: str, valid_from: str) -> list[ExtractionDecision]:
        decisions: list[ExtractionDecision] = []

        negation = _NEGATION_RE.search(text)
        if negation:
            subject = subject_from_text(text) or "location"
            decisions.append(
                ExtractionDecision("delete", subject, reason="negated fact")
            )

        delete = _DELETE_RE.search(text)
        if delete:
            target = delete.group("s").lower().strip()
            if target == "everything":
                decisions.append(ExtractionDecision("delete", "*", reason="forget everything"))
            elif target == "that":
                decisions.append(ExtractionDecision("delete", "*", reason="forget that"))
            else:
                subject = None
                for word, mapped in _SUBJECT_WORDS.items():
                    if word in target:
                        subject = mapped
                        break
                if subject:
                    decisions.append(ExtractionDecision("delete", subject, reason="explicit forget"))

        for subject, pattern in _FACT_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if not match:
                continue
            value = _clean(match.group("v"))
            if not value:
                continue
            # "I'm in Berlin this week" is temporary; "I live in Berlin" is not.
            temporary, valid_to = _temporary_valid_to(text, valid_from)
            if subject != "location":
                temporary = False
                valid_to = None
            decisions.append(
                ExtractionDecision(
                    "add", subject, value, is_temporary=temporary,
                    valid_to=valid_to, reason=f"matched {subject} pattern",
                )
            )
            break

        return decisions


def question_subject(question: str) -> str | None:
    lowered = question.lower()
    rules = (
        ("name", r"\b(?:name|called)\b"),
        ("email", r"\bemail\b"),
        ("phone", r"\bphone\b"),
        ("timezone", r"\btime ?zone\b"),
        ("allergy", r"\ballerg"),
        ("diet", r"\b(?:diet|dietary|eat)\b"),
        ("pet", r"\b(?:pet|dog|cat|animal)\b"),
        ("employer", r"\b(?:employer|company|work at|work for)\b|where .*\bwork\b"),
        ("job", r"\b(?:job|work as|profession|role|do for work)\b"),
        ("location", r"\b(?:live|living|staying|located|city|address)\b|\bwhere\b"),
    )
    for subject, pattern in rules:
        if re.search(pattern, lowered):
            return subject
    return None


def parse_at_time(text: str) -> str | None:
    """Return an ISO timestamp if the text mentions a concrete date."""
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if match:
        return match.group(1) + "T12:00:00Z"
    return None


def days_between(earlier: str, later: str) -> int:
    return int((parse_iso(later) - parse_iso(earlier)) / timedelta(days=1))
