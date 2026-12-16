"""
Run the full 2,199-question benchmark and report dev / held-out accuracy.

The split is a stable hash of the question id. Error analysis and rule changes
use the dev half only, so the held-out half shows whether a fix generalises.

    python src/run_benchmark.py
    python src/run_benchmark.py --output data/benchmark_results.json
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chatbot import KpopChatbot
from chatbot.comparison import ChatbotComparison

DATASET = "data/kpop_eval_2000_multihop_max3hop.json"


def is_dev(question_id: str) -> bool:
    return int(hashlib.md5(question_id.encode()).hexdigest(), 16) % 2 == 0


def unsupported_memberships(question, checker):
    """Artist-group pairs stated as fact by the benchmark but absent from the graph."""
    kg = checker.kg
    if question["answer"] == "Không" or "MEMBER_OF" not in question["relationships"]:
        return []
    match = re.search(r"đều là thành viên của (.+?)\.$", question["explanation"])
    groups = [e for e in question["entities"] if kg.get_entity_type(e) == "Group"]
    groups = [match.group(1)] if match else groups[:1]
    artists = [e for e in question["entities"] if kg.get_entity_type(e) == "Artist"]
    # Some names ("Seventeen") are groups that were wrongly stored as a member.
    if question["hops"] == 3:
        artists = question["entities"][1:2]
        groups = question["entities"][2:3]
    return [(a, g) for a in artists for g in groups if g not in checker.groups_of(a)]


def summarise(rows):
    return {"questions": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4)} if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--output", default="data/benchmark_results.json")
    args = parser.parse_args()

    with open(args.dataset, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    by_id = {q["id"]: q for q in questions}

    bot = KpopChatbot(llm_model=None, verbose=False)
    evaluation = ChatbotComparison(kpop_chatbot=bot).evaluate_kpop_chatbot(questions)

    rows, label_issues = [], []
    for r in evaluation.results:
        bad_pairs = unsupported_memberships(by_id[r.question_id], bot.fact_checker)
        if bad_pairs:
            label_issues.append({"id": r.question_id, "question": r.question, "unsupported": bad_pairs})
        rows.append({"id": r.question_id, "correct": r.is_correct, "dev": is_dev(r.question_id),
                     "category": r.category, "hops": r.hops, "label_issue": bool(bad_pairs),
                     "expected": r.correct_answer, "predicted": r.predicted_answer, "question": r.question})

    groups = defaultdict(list)
    for row in rows:
        groups[f"category: {row['category']}"].append(row)
        groups[f"hops: {row['hops']}"].append(row)
    report = {
        "all": summarise(rows),
        "dev": summarise([r for r in rows if r["dev"]]),
        "held_out": summarise([r for r in rows if not r["dev"]]),
        "breakdown": {k: summarise(v) for k, v in sorted(groups.items())},
        "avg_response_ms": round(evaluation.avg_response_time * 1000, 2),
        "questions_with_label_issues": len(label_issues),
        "label_issues": label_issues,
        "errors": [r for r in rows if not r["correct"]],
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    for key in ("all", "dev", "held_out"):
        print(f"{key:9s} {report[key]['accuracy']:.1%}  ({report[key]['questions']} questions)")
    for key, value in report["breakdown"].items():
        print(f"  {key:26s} {value['accuracy']:.1%}  ({value['questions']})")
    print(f"Average response time: {report['avg_response_ms']} ms")
    wrong_label = sum(r["label_issue"] for r in report["errors"])
    print(f"Errors: {len(report['errors'])}, of which {wrong_label} come from questions whose "
          f"own label states a membership the graph does not support")


if __name__ == "__main__":
    main()
