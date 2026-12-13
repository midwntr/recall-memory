"""Generate the synthetic multi-session conversations and eval questions.

Deterministic: the same seed always produces the same data. Run:

    python3 evals/generate_data.py

Outputs data/conversations.json, evals/questions.json and a 100-row
data/human_review_sample.csv for the owner to hand-check.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recall.models import to_iso

NAMES = [
    "Alice", "Bob", "Carla", "Diego", "Elena", "Farid", "Grace", "Hiro",
    "Ines", "Jonas", "Kavya", "Liam", "Maya", "Noah", "Olga", "Pablo",
    "Quinn", "Rosa", "Sam", "Tara", "Umar", "Vera", "Wei", "Xena",
    "Yusuf", "Zoe", "Aisha", "Bruno", "Clara", "Dmitri",
]
CITIES = [
    "Berlin", "Lisbon", "Oslo", "Madrid", "Prague", "Vienna", "Dublin",
    "Warsaw", "Athens", "Helsinki", "Porto", "Zurich", "Tallinn", "Riga",
]
JOBS = [
    "data engineer", "product designer", "backend developer", "nurse",
    "teacher", "accountant", "chef", "architect", "translator",
    "researcher", "mechanic", "photographer",
]
EMPLOYERS = [
    "Acme Robotics", "Northwind Labs", "Blue Harbor Bank", "Vertex Health",
    "Maple Studio", "Orbit Logistics", "Lumen Energy", "Cedar Legal",
]
DIETS = ["vegetarian", "vegan", "pescatarian", "omnivore", "gluten-free"]
PETS = ["dog", "cat", "rabbit", "parrot", "hamster"]
ALLERGIES = ["peanuts", "shellfish", "pollen", "penicillin", "latex"]
COLORS = ["teal", "orange", "purple", "green", "crimson"]

BASE = datetime(2025, 1, 5, 9, 0, tzinfo=timezone.utc)

DAY_OFFSETS = {
    "s1": 0, "s2": 14, "s3": 30, "s4": 45, "s5": 60, "s6": 75, "s7": 90, "s8": 120,
}


def at(days: int, minutes: int = 0) -> str:
    return to_iso(BASE + timedelta(days=days, minutes=minutes))


def build_persona(index: int) -> dict:
    rng = random.Random(1000 + index)
    name = NAMES[index]
    c1, c2, c3, temporary_city = rng.sample(CITIES, 4)
    job1, job2 = rng.sample(JOBS, 2)
    employer1, employer2 = rng.sample(EMPLOYERS, 2)
    diet = DIETS[index % len(DIETS)]
    pet = PETS[index % len(PETS)]
    allergy = ALLERGIES[index % len(ALLERGIES)]
    color = COLORS[index % len(COLORS)]
    user = f"persona-{index:02d}"

    messages = [
        ("s1", at(0, 0), f"Hi, my name is {name}."),
        ("s1", at(0, 1), f"I live in {c1}."),
        ("s1", at(0, 2), f"I work as a {job1}."),
        ("s1", at(0, 3), f"I work at {employer1}."),
        ("s1", at(0, 4), f"I am allergic to {allergy}."),
        ("s1", at(0, 5), f"I'm {diet}."),
        ("s1", at(0, 6), f"My pet is a {pet}."),
        ("s2", at(14), f"I moved to {c2}."),
        ("s3", at(30), f"Actually, I work as a {job2} now."),
        ("s4", at(45), f"I am staying in {temporary_city} this week."),
        ("s5", at(60), "Please forget my dietary preference."),
        ("s6", at(75), f"I still live in {c2}."),
        ("s7", at(90), f"I live in {c3}, not {c2}."),
        ("s8", at(120), f"I work at {employer2} now."),
    ]
    sessions: dict[str, list[dict]] = {}
    for session, sent_at, text in messages:
        sessions.setdefault(session, []).append({"sent_at": sent_at, "text": text})

    week_date = (BASE + timedelta(days=DAY_OFFSETS["s4"])).date().isoformat()
    questions = [
        ("update", at(16), f"Where does {name} live?", c2, [c1]),
        ("update_job", at(31), f"What does {name} do for work?", job2, [job1]),
        ("contradiction", at(91), f"Where does {name} live?", c3, [c2, c1]),
        ("temporary", at(46), f"Where is {name} staying during the week of {week_date}?",
         temporary_city, [c2, c3]),
        ("temporary_expired", at(55), f"Where does {name} live?", c2, [temporary_city]),
        ("deletion", at(61), f"What dietary preference does {name} have?", None, [diet]),
        ("never_stated", at(121), f"What is {name}'s favorite color?", None, []),
        ("history", at(0, 60), f"Where did {name} live in January?", c1, [c2, c3, temporary_city]),
        ("job_history", at(15), f"What did {name} do for work in January?", job1, [job2]),
        ("restate", at(76), f"Where does {name} live?", c2, [c1, c3]),
        ("employer", at(121), f"Where does {name} work?", employer2, [employer1]),
    ]

    all_values = sorted({c1, c2, c3, temporary_city, job1, job2, employer1,
                         employer2, diet, pet, allergy, name})
    split = "dev" if index < 20 else "test"
    question_records = []
    for q_index, (qtype, at_time, query, expected, forbidden) in enumerate(questions):
        question_records.append(
            {
                "id": f"{user}-q{q_index:02d}",
                "persona": user,
                "user": user,
                "split": split,
                "type": qtype,
                "query": query,
                "at_time": at_time,
                "expected": expected,
                "forbidden": forbidden,
            }
        )

    return {
        "user": user,
        "name": name,
        "split": split,
        "all_values": all_values,
        "sessions": [
            {"session_id": session, "messages": msgs}
            for session, msgs in sessions.items()
        ],
        "questions": question_records,
    }


def main() -> int:
    personas = [build_persona(index) for index in range(30)]
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "evals").mkdir(exist_ok=True)
    (ROOT / "data" / "conversations.json").write_text(
        json.dumps(personas, indent=2) + "\n", encoding="utf-8"
    )
    questions = [q for persona in personas for q in persona["questions"]]
    (ROOT / "evals" / "questions.json").write_text(
        json.dumps(questions, indent=2) + "\n", encoding="utf-8"
    )

    sample = questions[:: max(1, len(questions) // 100)][:100]
    with (ROOT / "data" / "human_review_sample.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["question_id", "persona", "type", "query", "at_time", "expected",
             "forbidden", "owner_verdict", "owner_notes"]
        )
        for question in sample:
            writer.writerow(
                [question["id"], question["persona"], question["type"], question["query"],
                 question["at_time"], question["expected"] or "",
                 "|".join(question["forbidden"]), "", ""]
            )

    dev = sum(1 for q in questions if q["split"] == "dev")
    print(json.dumps({
        "personas": len(personas),
        "questions": len(questions),
        "dev_questions": dev,
        "test_questions": len(questions) - dev,
        "review_sample": len(sample),
        "types": sorted({q["type"] for q in questions}),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
