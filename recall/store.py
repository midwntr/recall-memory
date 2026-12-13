from __future__ import annotations

import sqlite3
import struct
from abc import ABC, abstractmethod
from pathlib import Path

from .models import Fact, FactStatus, Message

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    session_id TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    subject TEXT NOT NULL,
    value TEXT NOT NULL,
    source_message_id INTEGER NOT NULL REFERENCES messages(message_id),
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'deleted')),
    is_temporary INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS facts_user_subject
    ON facts (user_id, subject, status);
CREATE INDEX IF NOT EXISTS facts_user_valid
    ON facts (user_id, valid_from, valid_to);

CREATE TRIGGER IF NOT EXISTS facts_source_message_same_user
BEFORE INSERT ON facts
FOR EACH ROW
WHEN (SELECT user_id FROM messages WHERE message_id = NEW.source_message_id)
     IS NOT NEW.user_id
BEGIN
    SELECT RAISE(ABORT, 'fact source message belongs to another user');
END;

CREATE TRIGGER IF NOT EXISTS facts_user_immutable
BEFORE UPDATE OF user_id ON facts
FOR EACH ROW
WHEN NEW.user_id IS NOT OLD.user_id
BEGIN
    SELECT RAISE(ABORT, 'fact user_id is immutable');
END;

CREATE TRIGGER IF NOT EXISTS messages_user_immutable
BEFORE UPDATE OF user_id ON messages
FOR EACH ROW
WHEN NEW.user_id IS NOT OLD.user_id
BEGIN
    SELECT RAISE(ABORT, 'message user_id is immutable');
END;
"""


def pack_embedding(vector: tuple[float, ...] | list[float]) -> bytes | None:
    if not vector:
        return None
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack_embedding(blob: bytes | None) -> tuple[float, ...]:
    if not blob:
        return ()
    return struct.unpack(f"<{len(blob) // 4}f", blob)


class Store(ABC):
    """Every read and write takes a user_id.

    The API is the first isolation boundary and the database schema is the
    second: rows carry user_id, foreign keys tie facts to their owner's
    messages, and the Postgres backend adds row-level security.
    """

    @abstractmethod
    def ensure_user(self, user_id: str) -> None: ...

    @abstractmethod
    def add_message(
        self, user_id: str, session_id: str, sent_at: str, text: str
    ) -> Message: ...

    @abstractmethod
    def insert_fact(
        self,
        user_id: str,
        subject: str,
        value: str,
        source_message_id: int,
        valid_from: str,
        valid_to: str | None,
        is_temporary: bool,
        embedding: tuple[float, ...],
    ) -> Fact: ...

    @abstractmethod
    def close_fact(self, user_id: str, fact_id: int, valid_to: str, status: str) -> None: ...

    @abstractmethod
    def delete_facts(self, user_id: str, subject: str, at_time: str) -> int: ...

    @abstractmethod
    def facts_for(
        self,
        user_id: str,
        subject: str | None = None,
        at_time: str | None = None,
        include_inactive: bool = False,
        include_deleted: bool = False,
    ) -> list[Fact]: ...

    @abstractmethod
    def messages_for(self, user_id: str) -> list[Message]: ...

    @abstractmethod
    def export(self, user_id: str) -> dict: ...

    @abstractmethod
    def cache_get(self, user_id: str, key: str) -> object | None: ...

    @abstractmethod
    def cache_put(self, user_id: str, key: str, value: object) -> None: ...

    @abstractmethod
    def cache_clear(self, user_id: str) -> None: ...

    def close(self) -> None:
        pass


class SQLiteStore(Store):
    """Local backend used for tests and the demo when Postgres is absent.

    It keeps the same invariants as the Postgres schema: owner columns on
    every row, same-owner triggers, and a user-scoped query API. It is not a
    replacement for Postgres row-level security, which the Postgres backend
    and `docker-compose.yml` provide.
    """

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._cache: dict[str, dict[str, object]] = {}

    # -- helpers ---------------------------------------------------------
    def _row_to_fact(self, row: sqlite3.Row) -> Fact:
        source = self.conn.execute(
            "SELECT text FROM messages WHERE message_id = ? AND user_id = ?",
            (row["source_message_id"], row["user_id"]),
        ).fetchone()
        return Fact(
            fact_id=row["fact_id"],
            user_id=row["user_id"],
            subject=row["subject"],
            value=row["value"],
            source_message_id=row["source_message_id"],
            source_text=source["text"] if source else "",
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            status=FactStatus(row["status"]),
            is_temporary=bool(row["is_temporary"]),
            embedding=unpack_embedding(row["embedding"]),
        )

    # -- writes ----------------------------------------------------------
    def ensure_user(self, user_id: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO users (user_id) VALUES (?)", (user_id,))
        self.conn.commit()

    def add_message(
        self, user_id: str, session_id: str, sent_at: str, text: str
    ) -> Message:
        self.ensure_user(user_id)
        cursor = self.conn.execute(
            "INSERT INTO messages (user_id, session_id, sent_at, text) VALUES (?, ?, ?, ?)",
            (user_id, session_id, sent_at, text),
        )
        self.conn.commit()
        self.cache_clear(user_id)
        return Message(cursor.lastrowid, user_id, session_id, sent_at, text)

    def insert_fact(
        self,
        user_id: str,
        subject: str,
        value: str,
        source_message_id: int,
        valid_from: str,
        valid_to: str | None,
        is_temporary: bool,
        embedding: tuple[float, ...],
        status: str = FactStatus.ACTIVE.value,
        created_at: str | None = None,
    ) -> Fact:
        cursor = self.conn.execute(
            """INSERT INTO facts (user_id, subject, value, source_message_id,
                   valid_from, valid_to, status, is_temporary, embedding, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user_id,
                subject,
                value,
                source_message_id,
                valid_from,
                valid_to,
                status,
                int(is_temporary),
                pack_embedding(embedding),
                created_at or valid_from,
            ),
        )
        self.conn.commit()
        self.cache_clear(user_id)
        row = self.conn.execute(
            "SELECT * FROM facts WHERE fact_id = ? AND user_id = ?",
            (cursor.lastrowid, user_id),
        ).fetchone()
        return self._row_to_fact(row)

    def close_fact(self, user_id: str, fact_id: int, valid_to: str, status: str) -> None:
        self.conn.execute(
            """UPDATE facts SET valid_to = ?, status = ?
               WHERE fact_id = ? AND user_id = ? AND status = 'active'""",
            (valid_to, status, fact_id, user_id),
        )
        self.conn.commit()
        self.cache_clear(user_id)

    def delete_facts(self, user_id: str, subject: str, at_time: str) -> int:
        doomed = self.conn.execute(
            """SELECT fact_id, value, source_message_id FROM facts
               WHERE user_id = ? AND subject = ?
                 AND status IN ('active', 'superseded')""",
            (user_id, subject),
        ).fetchall()
        for row in doomed:
            if row["value"] and row["value"] != "[deleted]":
                self.conn.execute(
                    """UPDATE messages SET text = REPLACE(text, ?, '[deleted]')
                       WHERE message_id = ? AND user_id = ?""",
                    (row["value"], row["source_message_id"], user_id),
                )
        cursor = self.conn.execute(
            """UPDATE facts
               SET status = 'deleted', value = '[deleted]', embedding = NULL,
                   valid_to = COALESCE(valid_to, ?)
               WHERE user_id = ? AND subject = ? AND status IN ('active', 'superseded')""",
            (at_time, user_id, subject),
        )
        self.conn.commit()
        self.cache_clear(user_id)
        return cursor.rowcount

    # -- reads -----------------------------------------------------------
    def facts_for(
        self,
        user_id: str,
        subject: str | None = None,
        at_time: str | None = None,
        include_inactive: bool = False,
        include_deleted: bool = False,
    ) -> list[Fact]:
        clauses = ["user_id = ?"]
        params: list[object] = [user_id]
        if include_deleted:
            pass
        elif include_inactive:
            clauses.append("status IN ('active', 'superseded', 'deleted')")
        else:
            clauses.append("status IN ('active', 'superseded')")
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if at_time is not None:
            clauses.append("valid_from <= ?")
            clauses.append("(valid_to IS NULL OR ? < valid_to)")
            params.extend([at_time, at_time])
        rows = self.conn.execute(
            f"""SELECT * FROM facts WHERE {' AND '.join(clauses)}
                ORDER BY valid_from, fact_id""",
            params,
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def messages_for(self, user_id: str) -> list[Message]:
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE user_id = ? ORDER BY sent_at, message_id",
            (user_id,),
        ).fetchall()
        return [
            Message(r["message_id"], r["user_id"], r["session_id"], r["sent_at"], r["text"])
            for r in rows
        ]

    def export(self, user_id: str) -> dict:
        return {
            "user": user_id,
            "messages": [
                {
                    "message_id": m.message_id,
                    "session_id": m.session_id,
                    "sent_at": m.sent_at,
                    "text": m.text,
                }
                for m in self.messages_for(user_id)
            ],
            "facts": [
                {
                    "fact_id": f.fact_id,
                    "subject": f.subject,
                    "value": f.value,
                    "status": f.status.value,
                    "valid_from": f.valid_from,
                    "valid_to": f.valid_to,
                    "source_message_id": f.source_message_id,
                    "is_temporary": f.is_temporary,
                }
                for f in self.facts_for(user_id)
            ],
        }

    # -- cache -----------------------------------------------------------
    def cache_get(self, user_id: str, key: str) -> object | None:
        return self._cache.get(user_id, {}).get(key)

    def cache_put(self, user_id: str, key: str, value: object) -> None:
        self._cache.setdefault(user_id, {})[key] = value

    def cache_clear(self, user_id: str) -> None:
        self._cache.pop(user_id, None)

    def close(self) -> None:
        self.conn.close()


def open_store(path: str | Path | None = None) -> Store:
    """Choose a backend from RECALL_DATABASE_URL.

    postgresql://... -> PostgresStore (requires psycopg and pgvector).
    Anything else, or unset -> SQLite at the given path (default in-memory).
    """
    import os

    url = os.environ.get("RECALL_DATABASE_URL", "")
    if url.startswith(("postgres://", "postgresql://")):
        from .store_postgres import PostgresStore

        return PostgresStore(url)
    return SQLiteStore(path or os.environ.get("RECALL_SQLITE_PATH", ":memory:"))
