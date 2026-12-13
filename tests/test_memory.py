from __future__ import annotations

import sqlite3
import unittest

from recall import FactStatus, MemoryService, SQLiteStore

T0 = "2025-01-01T10:00:00Z"
T1 = "2025-02-01T10:00:00Z"
T2 = "2025-03-01T10:00:00Z"


class StoreTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteStore()
        self.service = MemoryService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def seed(self, user: str = "alice") -> None:
        self.service.ingest(user, "Hi, my name is Alice.", T0, "s1")
        self.service.ingest(user, "I live in Berlin.", T0, "s1")
        self.service.ingest(user, "I am allergic to peanuts.", T0, "s1")


class IsolationTests(StoreTestCase):
    def test_search_never_crosses_users(self) -> None:
        self.seed("alice")
        self.service.ingest("bob", "I live in Oslo.", T0, "s1")
        result = self.service.search("alice", "where do I live?", T2)
        values = {hit.fact.value for hit in result.facts}
        self.assertIn("Berlin", values)
        self.assertNotIn("Oslo", values)

    def test_forget_is_scoped_to_one_user(self) -> None:
        self.seed("alice")
        self.service.ingest("bob", "I live in Oslo.", T0, "s1")
        self.service.forget("alice", "location", T2)
        bob = self.store.facts_for("bob", subject="location")
        self.assertEqual([fact.value for fact in bob], ["Oslo"])

    def test_export_is_scoped_to_one_user(self) -> None:
        self.seed("alice")
        self.service.ingest("bob", "I live in Oslo.", T0, "s1")
        dump = self.service.export("alice")
        self.assertNotIn("Oslo", str(dump))
        self.assertEqual(dump["user"], "alice")

    def test_database_rejects_fact_attached_to_other_users_message(self) -> None:
        self.seed("alice")
        bob_message = self.store.add_message("bob", "s1", T0, "I live in Oslo.")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.insert_fact(
                user_id="alice",
                subject="location",
                value="Oslo",
                source_message_id=bob_message.message_id,
                valid_from=T0,
                valid_to=None,
                is_temporary=False,
                embedding=(),
            )

    def test_database_rejects_owner_rewrite(self) -> None:
        self.seed("alice")
        fact = self.store.facts_for("alice", subject="location")[0]
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.conn.execute(
                "UPDATE facts SET user_id = 'bob' WHERE fact_id = ?", (fact.fact_id,)
            )

    def test_same_subject_history_is_independent_per_user(self) -> None:
        self.seed("alice")
        self.service.ingest("bob", "I live in Oslo.", T0, "s1")
        self.service.ingest("bob", "I moved to Lima.", T1, "s2")
        alice = self.store.facts_for("alice", subject="location")
        bob = self.store.facts_for("bob", subject="location")
        self.assertEqual([f.value for f in alice], ["Berlin"])
        self.assertEqual([f.value for f in bob], ["Oslo", "Lima"])

    def test_empty_user_cannot_read_another_users_facts(self) -> None:
        self.seed("alice")
        self.assertEqual(self.store.facts_for("nobody"), [])
        self.assertEqual(self.service.search("nobody", "where do I live?", T2).facts, ())


class DeletionTests(StoreTestCase):
    def test_deleted_fact_leaves_search_export_and_cache(self) -> None:
        self.seed("alice")
        before = self.service.search("alice", "peanut allergy", T2)
        self.assertTrue(any(h.fact.subject == "allergy" for h in before.facts))

        removed = self.service.forget("alice", "allergy", T2)
        self.assertEqual(removed, 1)

        after = self.service.search("alice", "peanut allergy", T2)
        self.assertFalse(any(h.fact.subject == "allergy" for h in after.facts))
        self.assertNotIn("peanut", after.context)
        self.assertNotIn("peanut", str(self.service.export("alice")))

    def test_deleted_fact_is_not_returned_for_past_times(self) -> None:
        self.seed("alice")
        self.service.forget("alice", "allergy", T2)
        past = self.store.facts_for("alice", at_time=T0)
        self.assertFalse(any(f.subject == "allergy" for f in past))
        audit = self.store.facts_for("alice", include_deleted=True)
        self.assertTrue(any(f.subject == "allergy" and f.status == FactStatus.DELETED for f in audit))

    def test_deleted_fact_text_and_embedding_are_purged_in_storage(self) -> None:
        self.seed("alice")
        self.service.forget("alice", "allergy", T2)
        row = self.store.conn.execute(
            "SELECT value, embedding, status FROM facts WHERE subject = 'allergy'"
        ).fetchone()
        self.assertEqual(row["value"], "[deleted]")
        self.assertIsNone(row["embedding"])
        self.assertEqual(row["status"], FactStatus.DELETED.value)

    def test_forget_all_subjects(self) -> None:
        self.seed("alice")
        self.service.ingest("alice", "Please forget everything.", T2, "s9")
        self.assertEqual(self.store.facts_for("alice", at_time=T2), [])

    def test_every_fact_links_to_its_source_message(self) -> None:
        self.seed("alice")
        for fact in self.store.facts_for("alice"):
            message = self.store.conn.execute(
                "SELECT user_id, text FROM messages WHERE message_id = ?",
                (fact.source_message_id,),
            ).fetchone()
            self.assertIsNotNone(message)
            self.assertEqual(message["user_id"], "alice")

    def test_update_closes_old_fact_instead_of_overwriting(self) -> None:
        self.seed("alice")
        self.service.ingest("alice", "I moved to Paris.", T1, "s2")
        history = self.store.facts_for("alice", subject="location")
        self.assertEqual([f.value for f in history], ["Berlin", "Paris"])
        old, new = history
        self.assertEqual(old.status, FactStatus.SUPERSEDED)
        self.assertEqual(old.valid_to, T1)
        self.assertEqual(new.status, FactStatus.ACTIVE)
        self.assertIsNone(new.valid_to)

    def test_identical_restatement_is_ignored(self) -> None:
        self.seed("alice")
        result = self.service.ingest("alice", "I still live in Berlin.", T1, "s2")
        self.assertEqual(result.applied[0]["action"], "ignore")
        self.assertEqual(len(self.store.facts_for("alice", subject="location")), 1)


if __name__ == "__main__":
    unittest.main()
