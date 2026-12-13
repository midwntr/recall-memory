# Recall

Assistant memory that forgets correctly: it adds, updates, expires and deletes facts, keeps the history that updates replace, and answers only from what is true at the time asked.

Most "chat with your history" systems retrieve the most similar chunk of text. That fails the moment a fact changes: the old chunk is still similar, still there, and still confident. Recall stores facts with a validity interval instead, so an update closes the old fact rather than overwriting it, and a deletion removes it from text, embeddings, summaries and caches.

## What it does

- `ingest(user, message)`: extracts facts and decides **add / update / ignore / delete**.
- `search(user, query, at_time)`: hybrid keyword + vector retrieval over facts valid at `at_time`, packed to a token budget.
- `forget(user, subject)`: deletes a subject's facts (or everything).
- `export(user)`: returns the user's messages and non-deleted facts.
- A small chat UI that shows which facts were used for each answer.

Every fact stores subject, value, source message, valid-from, valid-to and status. One user can never retrieve another's facts: the query API is user-scoped and the database enforces ownership (foreign keys + triggers in SQLite, row-level security in Postgres).

## Architecture

```text
message ----------------------------------------------------------+
                                                                  |
                         +---------------------+                  |
                         |  rule extractor     |  add/update/     |
                         |  (deterministic)    |  ignore/delete   |
                         +----------+----------+                  |
                                    |                             |
                                    v                             |
+----------------------------+   +-----------------------------+  |
| messages (owner-scoped)    |-->| facts                       |  |
| source of every fact       |   | subject, value, status,     |  |
+----------------------------+   | valid_from, valid_to,       |  |
                                 | embedding, source_message   |  |
                                 +--------------+--------------+  |
                                                |                 |
                          at_time filter ------+                 |
                                                v                 |
                                 +-----------------------------+  |
                                 | hybrid retrieval            |  |
                                 | BM25 + hashed vectors + RRF |  |
                                 | token budget packing       |  |
                                 +--------------+--------------+  |
                                                |                 |
                                                v                 |
                                 +-----------------------------+  |
                                 | answer from valid facts     |<-+
                                 | + facts used in the UI      |
                                 +-----------------------------+
```

The extractor, embedder and retriever are narrow interfaces. The defaults are deterministic and offline so behaviour is testable; an OpenAI-compatible embedding endpoint can be configured from `.env` without changing anything else.

## Quickstart

Core and tests need only the Python standard library.

```bash
python3 -m unittest discover -s tests -v
python3 evals/run_evals.py --split all
python3 -m recall.cli demo
```

The API and UI need FastAPI:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m recall.cli serve            # http://127.0.0.1:8000/
```

In the UI, say `I live in Berlin`, ask `Where do I live?`, say `I moved to Paris`, ask again, then `Forget location` and ask again: the answer becomes "I don't know" and the deleted fact no longer appears. Set the "as of" field to a past timestamp to see the superseded fact that history retains.

Postgres + pgvector (the backend the spec asks for) is defined in `docker-compose.yml`:

```bash
docker compose up --build            # requires a Docker daemon
```

Local tests use the SQLite adapter because this machine has no Docker daemon and no Postgres. Both backends implement the same `Store` interface and the same owner invariants; see `DECISIONS.md`.

## Evaluation

`evals/generate_data.py` deterministically builds 30 synthetic personas with multi-session conversations, then `evals/questions.json` holds 330 questions (11 per persona) covering updates, contradictions, temporary facts, expired temporary facts, deletions, never-stated facts, historical as-of questions and restatements. The split is by persona: 20 dev / 10 test. No persona appears in both.

`evals/run_evals.py` scores three systems: the memory service and two baselines (full history, plain vector search over messages), plus a keyword baseline. The gate runs on the dev split; test numbers are reported and never used for tuning.

Metrics: **current-fact accuracy** (the answer contains the value true at `at_time`), **outdated answer rate** (the answer contains a superseded, expired or deleted value), **invented fact rate** (an answer to a never-stated question, or a value the persona never stated), **leaks after deletion** (a deleted value appears), plus mean context tokens and mean query latency.

## Results

Test split, 110 held-out questions, from `make eval` (`evals/results.json`):

```text
system                 current-fact acc  outdated rate  invented rate  leaks  mean tokens
recall_hybrid          1.000             0.000          0.000          0      32.0
baseline_full_history  0.333             0.455          0.182          10     82.6
baseline_vector        0.511             0.373          0.091          0      17.0
baseline_keyword       0.444             0.273          0.091          0      19.1
```

Mean query latency on the same run was 0.42 ms for Recall, 0.27 ms for full history, 0.43 ms for vector and 0.10 ms for keyword. These are tiny because everything is local and there is no model call; they say nothing about network or model latency.

Retrieval ablation on the dev split, from `make ablation` (`evals/ablation.json`):

```text
retrieval mode         current-fact acc  outdated rate  mean tokens
keyword                1.000             0.000          31.4
vector                 0.117             0.000          14.4
hybrid                 1.000             0.000          33.0
hybrid, no time filter 0.400             0.345          46.9
```

The ablation is the point: dropping the `at_time` filter costs 60 points of accuracy and brings back a 34.5% outdated-answer rate. Hybrid and keyword tie on this set; the hashed vector side is weak on short facts.

Resume bullet, filled only from the script above:

> Built an assistant memory service that cut outdated answers from 45.5% to 0.0% on 110 held-out questions.

## Analysed failures

- **Full history** answers the most recent mention, so it says the temporary city after it expires and the old city for as-of questions. It never applies deletions, which is where all 10 test-set leaks come from.
- **Plain vector search** retrieves similar *messages*, not facts: it cannot tell an old value from a new one, so it mixes them. Its unknown accuracy is 0.5 because a similar message always exists.
- **Recall** has zero failures on this set. That is a statement about the pipeline and the fixtures agreeing, not about production extraction quality: the conversations were generated from templates the rule extractor understands. The weak spot visible in the ablation is the hashed vector side; the keyword side carries retrieval here.

## Limitations and next steps

- The eval data is synthetic and template-generated. The next step is paraphrased, independently written conversations, then an LLM extractor scored against the same contract.
- The 100-question owner hand-check sample is in `data/human_review_sample.csv` with empty verdict columns. It has **not** been hand-checked; the owner must do that, and the agent cannot stand in for it.
- The hashed embedding is a deterministic mock. A real embedding model would improve the vector side, especially on paraphrases.
- Temporary and permanent facts can both be valid at once; the answerer prefers temporary facts only when the question says "staying" or "week of". That heuristic is simple and not always right.
- Postgres + pgvector and the Docker image are written but were not run in this environment (no Docker daemon, no Postgres). Only the SQLite backend is verified here.
- Deletion redacts the value in the fact and in the source message, and clears the cache. A production system would also need backups, replicas and derived summaries in the deletion path.
- No authentication on the API; user ids are trusted. The database isolation is real, the HTTP identity layer is not.
- Latency is sub-millisecond because nothing calls a model. A real deployment needs p95 latency and cost tracking.

## Two-minute demo

```bash
make test          # 38 unit tests: isolation, deletion, updates, retrieval
make demo          # scripted update / expiry / delete walkthrough
make eval          # full table + gate
make ablation      # retrieval ablation table
make serve         # chat UI; forget a fact and ask again
```

## Sources

- [Anthropic: demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
- [OpenAI: evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
- [pgvector](https://github.com/pgvector/pgvector)
- [PostgreSQL row security policies](https://www.postgresql.org/docs/current/ddl-rowsecurity.html)
