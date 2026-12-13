# Decisions

Choices made while building Recall, with the options that were rejected. The spec asked for a record after every milestone, so entries are grouped by milestone.

## Environment constraint (affects milestone 1)

The spec asks for PostgreSQL + pgvector. This machine has no Docker daemon, no PostgreSQL server and no Go, so Postgres cannot be run or verified here.

- **Chosen:** implement the real Postgres backend (`recall/store_postgres.py`) with a `vector(384)` column, an HNSW index and row-level security, plus `docker-compose.yml` using `pgvector/pgvector:pg16`. Verify everything verifiable locally against a SQLite adapter (`recall/store.py`) that keeps the same invariants: `user_id` on every row, foreign keys, and triggers that reject a fact attached to another user's message or an owner rewrite.
- **Rejected:** silently swapping Postgres for SQLite (the spec's database requirement would be lost) and pretending the Postgres path was tested. It was not; the README and the test suite say so.
- **Spec ambiguity:** "use SQLite only where the spec explicitly requires it" conflicts with an environment that cannot run Postgres. The resolution above keeps the Postgres deliverable and labels the SQLite adapter as a local verification backend, not a replacement.

## Milestone 1: schema and API

- **Half-open validity intervals** `[valid_from, valid_to)`, `valid_to = NULL` meaning "still true". Rejected: a single `current_value` per subject, which loses history and cannot answer as-of questions.
- **Updates close, never overwrite.** The old row becomes `superseded` with `valid_to` set. Rejected: updating the row in place.
- **Isolation in depth:** every store method takes `user_id`; SQLite adds owner triggers; Postgres adds RLS keyed on `current_setting('recall.user_id')`. Rejected: filtering only in the service layer, which one forgotten `WHERE` would break.
- **Deletion is a purge, not just a flag:** the fact value is replaced with `[deleted]`, the embedding is set to NULL, the value is redacted from the source message, and the user's cache is cleared. Rejected: a soft `deleted` flag alone (the text and embedding would still be recoverable) and a hard `DELETE` (loses the audit tombstone). Trade-off: the message row survives without the deleted value.
- **SQLite stored embeddings as packed float32 BLOBs**; Postgres uses `vector(384)`.

## Milestone 2: data and baselines

- **Deterministic synthetic data** from `evals/generate_data.py` (seeded, committed output) rather than hand-written conversations. Rejected: real personal data (out of scope and a privacy problem) and LLM-generated data (non-deterministic, needs a key, not offline).
- **Split by persona, 20 dev / 10 test.** The gate runs on dev only. Rejected: a random question-level split, which leaks a persona's facts across splits, and gating on test, which is tuning on test.
- **Baselines:** full history (whole conversation, latest mention wins, no time filter, no deletions), plain vector search over messages, and a keyword baseline. Rejected: only comparing against one strawman.
- **Latency** is measured around each query with `time.perf_counter`. It is indicative only: everything is local and there is no model call.

## Milestone 3: extraction and updates

- **Rule-based extractor** (`RuleExtractor`) with explicit patterns per subject, plus delete and negation handling. Rejected: an LLM-only extractor, which cannot run offline, is non-deterministic and cannot be unit-tested without a key. The `extract(text, valid_from)` interface is what an LLM extractor would implement.
- **Temporary facts do not close permanent ones.** "I'm in Rome this week" is a separate fact with `valid_to`; it does not supersede "I live in Berlin". Rejected: treating every location statement as a move.
- **Restating the same value is `ignore`,** not a new fact.
- **Contradictions are scored per type** (`contradiction` in the per-type table) and resolved latest-wins, with the old value retained for as-of questions.
- Temporal phrases (`this week`, `until YYYY-MM-DD`, `for two weeks`) set `valid_to`; anything else is permanent.

## Milestone 4: hybrid retrieval

- **BM25 + hashed character/word vectors, fused with reciprocal rank fusion,** packed to a token budget. Rejected: vector-only, which the ablation scores at 0.117 accuracy on dev.
- **Subject aliases in the indexed text** (`location (live lives moved staying city ...)`). This is a small explicit ontology so a question phrased "where do I live" matches a fact sourced from "I moved to". Rejected: relying on the source message wording alone.
- **The ablation includes `hybrid_no_temporal`** to isolate the value of the time filter, which is the core claim of the project.
- The hashed embedder is a clearly labelled local mock; `OpenAIEmbedder` is the optional real adapter, configured from `RECALL_EMBEDDING_BASE_URL` and never used by tests or evals.

## Milestone 5: UI and CI

- **FastAPI app with an inline HTML chat UI** that lists the facts used under each answer and has a "forget" control, so deletion is visible in the demo. Rejected: a separate frontend build (out of scope, more dependencies).
- **CI** (`.github/workflows/tests.yml`) runs unit tests and the eval gate on Python 3.12. The local interpreter is 3.14; nothing in the project depends on a 3.14-only feature.
- Gate thresholds: dev current-fact accuracy >= 0.85, outdated rate <= 0.10, zero leaks.

## Metric definitions

- current-fact accuracy: answer contains the expected value (answerable questions only).
- unknown accuracy: correct "I don't know" on never-stated and deleted-fact questions.
- outdated answer rate: answer contains a forbidden (superseded, expired or deleted) value.
- invented fact rate: a non-unknown answer to a never-stated question, or a value the persona never stated.
- leaks after deletion: deletion questions whose deleted value appears in the answer.

## Known gaps

- The 100-question hand-check sample is generated but not checked; that is the owner's job.
- Postgres backend and compose file are unverified in this environment.
- The vector side is weak with the hashed mock; paraphrases would expose it.
- The extractor is template-shaped; real conversational text will need an LLM extractor and a larger, independently labelled set.
