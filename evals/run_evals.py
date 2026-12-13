from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recall.evaluate import (
    load_personas,
    load_questions,
    markdown_table,
    report,
    run,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Recall memory evaluation")
    parser.add_argument("--personas", type=Path, default=ROOT / "data" / "conversations.json")
    parser.add_argument("--questions", type=Path, default=ROOT / "evals" / "questions.json")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--ablation", action="store_true", help="run retrieval ablations on dev")
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    parser.add_argument("--max-outdated", type=float, default=0.10)
    parser.add_argument("--max-leaks", type=int, default=0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    personas = load_personas(args.personas)
    questions = load_questions(args.questions)

    splits = ["dev", "test"] if args.split == "all" else [args.split]
    output: dict = {}
    for split in splits:
        outcomes = run(personas, questions, split=split, budget=args.budget)
        data = report(outcomes)
        output[split] = data
        print(f"\n## {split} split")
        print(markdown_table(data))
        print("\nper type (recall_hybrid):")
        for qtype, counts in data["per_type"]["recall_hybrid"].items():
            print(f"  {qtype:18s} n={counts['n']:3d} correct={counts['correct']:3d} "
                  f"outdated={counts['outdated']:3d} leaks={counts['leaks']}")

    ablation_data = None
    if args.ablation:
        outcomes = run(personas, questions, split="dev", budget=args.budget,
                       include_ablations=True)
        ablation_data = report(outcomes)
        print("\n## retrieval ablation (dev split)")
        print(markdown_table(ablation_data))
        output["ablation_dev"] = ablation_data

    if args.json_out:
        args.json_out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    gate = output["dev" if "dev" in output else splits[0]]["systems"]["recall_hybrid"]
    failures = []
    if gate["current_fact_accuracy"] < args.min_accuracy:
        failures.append(
            f"current_fact_accuracy {gate['current_fact_accuracy']:.3f} < {args.min_accuracy}"
        )
    if gate["outdated_answer_rate"] > args.max_outdated:
        failures.append(
            f"outdated_answer_rate {gate['outdated_answer_rate']:.3f} > {args.max_outdated}"
        )
    if gate["leaks_after_deletion"] > args.max_leaks:
        failures.append(
            f"leaks_after_deletion {gate['leaks_after_deletion']} > {args.max_leaks}"
        )
    if failures:
        print("\nGATE FAILED: " + "; ".join(failures))
        return 1
    print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
