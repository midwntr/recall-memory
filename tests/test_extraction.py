from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from recall import (
    FactStatus,
    FactRetriever,
    HashedEmbedder,
    MemoryService,
    RuleExtractor,
    SQLiteStore,
    question_subject,
)
from recall.models import to_iso

T0 = "2025-01-05T09:00:00Z"
T1 = "2025-02-05T09:00:00Z"
T2 = "2025-03-05T09:00:00Z"


class ExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = RuleExtractor()

    def actions(self, text: str) -> list[str]:
        return [d.action for d in self.extractor.extract(text, T0)]

    def test_add_fact(self) -> None:
        [decision] = self.extractor.extract("I live in Berlin.", T0)
        self.assertEqual((decision.action, decision.subject, decision.value),
                         ("add", "location", "Berlin"))

    def test_explicit_delete(self) -> None:
        [decision] = self.extractor.extract("Please forget my dietary preference.", T0)
        self.assertEqual((decision.action, decision.subject), ("delete", "diet"))

    def test_forget_everything(self) -> None:
        [decision] = self.extractor.extract("Forget everything.", T0)
        self.assertEqual((decision.action, decision.subject), ("delete", "*"))

    def test_negated_fact_is_delete(self) -> None:
        decisions = self.extractor.extract("I don't live in Berlin anymore.", T0)
        self.assertIn("delete", [d.action for d in decisions])

    def test_temporary_fact_gets_expiry(self) -> None:
        [decision] = self.extractor.extract("I am in Rome this week.", T0)
        self.assertTrue(decision.is_temporary)
        self.assertIsNotNone(decision.valid_to)

    def test_until_date_is_honoured(self) -> None:
        [decision] = self.extractor.extract("I am staying in Rome until 2025-01-20.", T0)
        self.assertEqual(decision.valid_to, "2025-01-20T00:00:00Z")

    def test_non_fact_message_extracts_nothing(self) -> None:
        self.assertEqual(self.extractor.extract("Thanks, that helps!", T0), [])

    def test_question_subject_routing(self) -> None:
        self.assertEqual(question_subject("Where does Alice live?"), "location")
        self.assertEqual(question_subject("Where does Alice work?"), "employer")
        self.assertEqual(question_subject("What is Alice's favorite color?"), None)


class UpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteStore()
        self.service = MemoryService(self.store)
        self.service.ingest("alice", "I live in Berlin.", T0)

    def tearDown(self) -> None:
        self.store.close()

    def test_update_closes_previous_fact(self) -> None:
        result = self.service.ingest("alice", "I moved to Paris.", T1)
        self.assertEqual(result.applied[0]["action"], "update")
        history = self.store.facts_for("alice", subject="location")
        self.assertEqual([(f.value, f.status.value) for f in history],
                         [("Berlin", "superseded"), ("Paris", "active")])

    def test_contradiction_keeps_latest_truth(self) -> None:
        self.service.ingest("alice", "I moved to Paris.", T1)
        self.service.ingest("alice", "I live in Rome, not Paris.", T2)
        answer = self.service.answer("alice", "Where does Alice live?", T2)
        self.assertIn("Rome", answer.text)
        self.assertNotIn("Paris", answer.text)

    def test_old_fact_still_answerable_as_of_past_time(self) -> None:
        self.service.ingest("alice", "I moved to Paris.", T1)
        answer = self.service.answer("alice", "Where did Alice live in January?", T0)
        self.assertIn("Berlin", answer.text)

    def test_temporary_fact_does_not_close_permanent_fact(self) -> None:
        self.service.ingest("alice", "I am staying in Rome this week.", T1)
        permanent = [
            f for f in self.store.facts_for("alice", subject="location")
            if not f.is_temporary
        ]
        self.assertEqual([f.value for f in permanent], ["Berlin"])

    def test_temporary_fact_expires(self) -> None:
        self.service.ingest("alice", "I am staying in Rome this week.", T1)
        during = self.service.answer(
            "alice", "Where is Alice staying during the week?", "2025-02-06T09:00:00Z"
        )
        self.assertIn("Rome", during.text)
        after = self.service.answer("alice", "Where does Alice live?", "2025-03-01T09:00:00Z")
        self.assertIn("Berlin", after.text)
        self.assertNotIn("Rome", after.text)

    def test_ignore_duplicate(self) -> None:
        result = self.service.ingest("alice", "I still live in Berlin.", T1)
        self.assertEqual(result.applied[0]["action"], "ignore")
        self.assertEqual(len(self.store.facts_for("alice", subject="location")), 1)


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteStore()
        self.service = MemoryService(self.store)
        for offset, text in enumerate(
            ["I live in Berlin.", "I work as a nurse.", "I am allergic to pollen.",
             "My pet is a dog."]
        ):
            self.service.ingest("alice", text, to_iso(
                datetime(2025, 1, 5, tzinfo=timezone.utc) + timedelta(minutes=offset)
            ))

    def tearDown(self) -> None:
        self.store.close()

    def test_hybrid_finds_relevant_fact(self) -> None:
        result = self.service.search("alice", "where do I live?", T2)
        self.assertEqual(result.facts[0].fact.subject, "location")

    def test_token_budget_is_respected(self) -> None:
        result = self.service.search("alice", "tell me about myself", T2, budget_tokens=8)
        self.assertLessEqual(result.tokens, 8)
        self.assertLessEqual(len(result.facts), 4)

    def test_mode_changes_ranking(self) -> None:
        keyword = self.service.search("alice", "pollen", T2, mode="keyword")
        vector = self.service.search("alice", "pollen", T2, mode="vector")
        self.assertEqual(keyword.facts[0].fact.subject, "allergy")
        self.assertTrue(vector.facts)

    def test_no_temporal_mode_can_return_superseded_fact(self) -> None:
        self.service.ingest("alice", "I moved to Paris.", T2)
        temporal = self.service.search("alice", "where do I live?", T2)
        no_temporal = self.service.search("alice", "where do I live?", T2,
                                          mode="hybrid_no_temporal")
        self.assertFalse(any(h.fact.status == FactStatus.SUPERSEDED for h in temporal.facts))
        self.assertTrue(any(h.fact.status == FactStatus.SUPERSEDED for h in no_temporal.facts))

    def test_unknown_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FactRetriever(HashedEmbedder()).retrieve([], "q", mode="nope")


if __name__ == "__main__":
    unittest.main()
