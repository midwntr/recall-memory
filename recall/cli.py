from __future__ import annotations

import argparse
import json

from .embeddings import default_embedder
from .service import MemoryService
from .store import SQLiteStore, open_store

DEMO = [
    ("2025-01-05T09:00:00Z", "I live in Berlin."),
    ("2025-01-05T09:01:00Z", "I'm vegetarian."),
    ("2025-02-01T09:00:00Z", "I moved to Paris."),
    ("2025-03-01T09:00:00Z", "I am staying in Rome this week."),
    ("2025-04-01T09:00:00Z", "Please forget my dietary preference."),
]


def demo() -> int:
    service = MemoryService(SQLiteStore())
    user = "demo"
    for sent_at, message in DEMO:
        result = service.ingest(user, message, sent_at)
        applied = ", ".join(
            f"{a['action']} {a.get('subject', ','.join(a.get('subjects', [])))}"
            + (f"={a.get('value')}" if a.get("value") else "")
            for a in result.applied
        )
        print(f"{sent_at}  you: {message}")
        print(f"                       memory: {applied or 'nothing'}")

    print("\nQuestions:")
    checks = [
        ("Where does the user live?", "2025-02-02T00:00:00Z"),
        ("Where did the user live in January?", "2025-01-15T00:00:00Z"),
        ("Where is the user staying this week?", "2025-03-02T00:00:00Z"),
        ("Where does the user live?", "2025-03-10T00:00:00Z"),
        ("What dietary preference does the user have?", "2025-04-02T00:00:00Z"),
    ]
    for question, at_time in checks:
        answer = service.answer(user, question, at_time)
        facts = "; ".join(f"{f.subject}={f.value}" for f in answer.facts) or "no facts"
        print(f"  {question}  (as of {at_time})")
        print(f"    -> {answer.text}   [{facts}]")

    print("\nExport after deletion (no dietary fact):")
    print(json.dumps(service.export(user)["facts"], indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Recall assistant memory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="scripted update/expiry/delete walkthrough")
    sub.add_parser("serve", help="run the FastAPI app and chat UI")
    sub.add_parser("embedder", help="show the configured embedding backend")

    ingest = sub.add_parser("ingest", help="store one message")
    ingest.add_argument("user")
    ingest.add_argument("message")
    ingest.add_argument("--at", required=True)
    search = sub.add_parser("search", help="search a user's memory")
    search.add_argument("user")
    search.add_argument("query")
    search.add_argument("--at", required=True)
    answer = sub.add_parser("answer", help="answer a question from memory")
    answer.add_argument("user")
    answer.add_argument("question")
    answer.add_argument("--at", required=True)
    forget = sub.add_parser("forget", help="delete a subject from memory")
    forget.add_argument("user")
    forget.add_argument("subject")
    forget.add_argument("--at", required=True)
    export = sub.add_parser("export", help="export a user's memory")
    export.add_argument("user")
    args = parser.parse_args()

    if args.command == "demo":
        return demo()
    if args.command == "serve":
        import uvicorn

        uvicorn.run("recall.api:create_app", factory=True, host="127.0.0.1", port=8000)
        return 0
    if args.command == "embedder":
        embedder = default_embedder()
        print(json.dumps({"name": embedder.name, "dimensions": embedder.dimensions}))
        return 0

    store = open_store()
    service = MemoryService(store)
    if args.command == "ingest":
        result = service.ingest(args.user, args.message, args.at)
        print(json.dumps([a for a in result.applied], indent=2))
    elif args.command == "search":
        result = service.search(args.user, args.query, args.at)
        print(json.dumps({"context": result.context, "tokens": result.tokens}, indent=2))
    elif args.command == "answer":
        result = service.answer(args.user, args.question, args.at)
        print(json.dumps({"answer": result.text, "unknown": result.unknown}, indent=2))
    elif args.command == "forget":
        print(json.dumps({"removed": service.forget(args.user, args.subject, args.at)}))
    elif args.command == "export":
        print(json.dumps(service.export(args.user), indent=2))
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
