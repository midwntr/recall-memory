from __future__ import annotations

from .models import Fact, FactStatus, Message
from .store import Store

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS messages (
    message_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    session_id TEXT NOT NULL,
    sent_at TIMESTAMPTZ NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    fact_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    subject TEXT NOT NULL,
    value TEXT NOT NULL,
    source_message_id BIGINT NOT NULL REFERENCES messages(message_id),
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ,
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'deleted')),
    is_temporary BOOLEAN NOT NULL DEFAULT FALSE,
    embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS facts_user_subject
    ON facts (user_id, subject, status);
CREATE INDEX IF NOT EXISTS facts_embedding
    ON facts USING hnsw (embedding vector_cosine_ops);

ALTER TABLE messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE facts ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS messages_owner ON messages;
CREATE POLICY messages_owner ON messages
    USING (user_id = current_setting('recall.user_id', true))
    WITH CHECK (user_id = current_setting('recall.user_id', true));

DROP POLICY IF EXISTS facts_owner ON facts;
CREATE POLICY facts_owner ON facts
    USING (user_id = current_setting('recall.user_id', true))
    WITH CHECK (user_id = current_setting('recall.user_id', true));
"""


def _iso(value) -> str | None:
    if value is None:
        return None
    return value.isoformat().replace("+00:00", "Z")


class PostgresStore(Store):
    """Postgres + pgvector backend with row-level security.

    This backend is what `docker-compose.yml` runs. It could not be exercised
    in this environment (no Postgres available), so the local test suite runs
    against SQLiteStore instead; see DECISIONS.md.
    """

    def __init__(self, dsn: str):
        import psycopg

        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute(SCHEMA)
        self._current_user: str | None = None

    def _scope(self, user_id: str) -> None:
        self.conn.execute("SELECT set_config('recall.user_id', %s, false)", (user_id,))
        self._current_user = user_id

    def ensure_user(self, user_id: str) -> None:
        self._scope(user_id)
        self.conn.execute(
            "INSERT INTO users (user_id) VALUES (%s) ON CONFLICT DO NOTHING", (user_id,)
        )

    def add_message(self, user_id, session_id, sent_at, text) -> Message:
        self.ensure_user(user_id)
        row = self.conn.execute(
            """INSERT INTO messages (user_id, session_id, sent_at, text)
               VALUES (%s, %s, %s, %s) RETURNING message_id""",
            (user_id, session_id, sent_at, text),
        ).fetchone()
        self.cache_clear(user_id)
        return Message(row[0], user_id, session_id, sent_at, text)

    def insert_fact(
        self, user_id, subject, value, source_message_id, valid_from, valid_to,
        is_temporary, embedding,
    ) -> Fact:
        self._scope(user_id)
        vector = "[" + ",".join(f"{x:.8f}" for x in embedding) + "]" if embedding else None
        row = self.conn.execute(
            """INSERT INTO facts (user_id, subject, value, source_message_id,
                   valid_from, valid_to, status, is_temporary, embedding)
               VALUES (%s, %s, %s, %s, %s, %s, 'active', %s, %s)
               RETURNING fact_id""",
            (user_id, subject, value, source_message_id, valid_from, valid_to,
             is_temporary, vector),
        ).fetchone()
        self.cache_clear(user_id)
        return next(
            (f for f in self.facts_for(user_id, include_inactive=True) if f.fact_id == row[0]),
            None,
        )

    def close_fact(self, user_id, fact_id, valid_to, status) -> None:
        self._scope(user_id)
        self.conn.execute(
            """UPDATE facts SET valid_to = %s, status = %s
               WHERE fact_id = %s AND user_id = %s AND status = 'active'""",
            (valid_to, status, fact_id, user_id),
        )
        self.cache_clear(user_id)

    def delete_facts(self, user_id, subject, at_time) -> int:
        self._scope(user_id)
        doomed = self.conn.execute(
            """SELECT fact_id, value, source_message_id FROM facts
               WHERE user_id = %s AND subject = %s
                 AND status IN ('active', 'superseded')""",
            (user_id, subject),
        ).fetchall()
        for value, message_id in [(r[1], r[2]) for r in doomed]:
            if value and value != "[deleted]":
                self.conn.execute(
                    """UPDATE messages SET text = replace(text, %s, '[deleted]')
                       WHERE message_id = %s AND user_id = %s""",
                    (value, message_id, user_id),
                )
        cursor = self.conn.execute(
            """UPDATE facts SET status = 'deleted', value = '[deleted]',
                   embedding = NULL, valid_to = COALESCE(valid_to, %s)
               WHERE user_id = %s AND subject = %s
                 AND status IN ('active', 'superseded')""",
            (at_time, user_id, subject),
        )
        self.cache_clear(user_id)
        return cursor.rowcount

    def facts_for(self, user_id, subject=None, at_time=None, include_inactive=False,
                  include_deleted=False):
        self._scope(user_id)
        clauses = ["f.user_id = %s"]
        params: list[object] = [user_id]
        if include_deleted:
            pass
        elif include_inactive:
            clauses.append("f.status IN ('active', 'superseded', 'deleted')")
        else:
            clauses.append("f.status IN ('active', 'superseded')")
        if subject is not None:
            clauses.append("f.subject = %s")
            params.append(subject)
        if at_time is not None:
            clauses.append("f.valid_from <= %s")
            clauses.append("(f.valid_to IS NULL OR %s < f.valid_to)")
            params.extend([at_time, at_time])
        rows = self.conn.execute(
            f"""SELECT f.*, m.text AS source_text
                FROM facts f JOIN messages m ON m.message_id = f.source_message_id
                WHERE {' AND '.join(clauses)}
                ORDER BY f.valid_from, f.fact_id""",
            params,
        ).fetchall()
        return [
            Fact(
                fact_id=r[0], user_id=r[1], subject=r[2], value=r[3],
                source_message_id=r[4], source_text=r[-1],
                valid_from=_iso(r[5]), valid_to=_iso(r[6]),
                status=FactStatus(r[7]), is_temporary=r[8],
                embedding=tuple(r[9]) if r[9] else (),
            )
            for r in rows
        ]

    def messages_for(self, user_id):
        self._scope(user_id)
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE user_id = %s ORDER BY sent_at, message_id",
            (user_id,),
        ).fetchall()
        return [
            Message(r[0], r[1], r[2], _iso(r[3]), r[4]) for r in rows
        ]

    def export(self, user_id) -> dict:
        return {
            "user": user_id,
            "messages": [
                {"message_id": m.message_id, "session_id": m.session_id,
                 "sent_at": m.sent_at, "text": m.text}
                for m in self.messages_for(user_id)
            ],
            "facts": [
                {"fact_id": f.fact_id, "subject": f.subject, "value": f.value,
                 "status": f.status.value, "valid_from": f.valid_from,
                 "valid_to": f.valid_to, "source_message_id": f.source_message_id,
                 "is_temporary": f.is_temporary}
                for f in self.facts_for(user_id)
            ],
        }

    def cache_get(self, user_id, key):
        return None

    def cache_put(self, user_id, key, value):
        return None

    def cache_clear(self, user_id):
        return None

    def close(self):
        self.conn.close()
