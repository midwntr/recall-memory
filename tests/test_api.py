from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from recall import MemoryService, SQLiteStore
from recall.api import create_app

T0 = "2025-01-05T09:00:00Z"
T1 = "2025-02-05T09:00:00Z"


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteStore()
        self.service = MemoryService(self.store)
        self.client = TestClient(create_app(service=self.service, store=self.store))

    def tearDown(self) -> None:
        self.store.close()

    def ingest(self, user: str, message: str, at: str = T0) -> dict:
        response = self.client.post(
            f"/users/{user}/ingest", json={"message": message, "sent_at": at}
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def answer(self, user: str, q: str, at: str = T1) -> dict:
        response = self.client.get(f"/users/{user}/answer", params={"q": q, "at": at})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_ingest_and_answer(self) -> None:
        self.ingest("alice", "I live in Berlin.")
        data = self.answer("alice", "Where does Alice live?")
        self.assertIn("Berlin", data["answer"])
        self.assertFalse(data["unknown"])
        self.assertEqual(data["facts_used"][0]["subject"], "location")

    def test_deleted_fact_cannot_be_recalled_via_api(self) -> None:
        self.ingest("alice", "I'm vegetarian.")
        before = self.answer("alice", "What dietary preference does Alice have?")
        self.assertIn("vegetarian", before["answer"])

        response = self.client.post(
            f"/users/{'alice'}/forget", json={"subject": "diet", "at_time": T1}
        )
        self.assertEqual(response.json()["removed"], 1)

        after = self.answer("alice", "What dietary preference does Alice have?")
        self.assertTrue(after["unknown"])
        self.assertEqual(after["facts_used"], [])
        self.assertNotIn("vegetarian", str(self.client.get("/users/alice/export").json()))

    def test_api_isolation_between_users(self) -> None:
        self.ingest("alice", "I live in Berlin.")
        self.ingest("bob", "I live in Oslo.")
        alice = self.client.get(
            "/users/alice/search", params={"q": "where do I live", "at": T1}
        ).json()
        self.assertIn("Berlin", str(alice))
        self.assertNotIn("Oslo", str(alice))

    def test_ui_page_served(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Recall", response.text)

    def test_health(self) -> None:
        self.assertEqual(self.client.get("/health").json()["backend"], "SQLiteStore")


if __name__ == "__main__":
    unittest.main()
