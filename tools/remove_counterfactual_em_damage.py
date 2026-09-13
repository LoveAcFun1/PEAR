#!/usr/bin/env python3
"""Remove training states whose prefix EM changes from true to false."""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    """Map saved Qwen EM results to the final selector data and filter damage states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--raw-glob", required=True)
    parser.add_argument("--counterfactual-em", type=Path, required=True)
    parser.add_argument("--base-em", type=Path, required=True)
    args = parser.parse_args()

    for path in (args.input, args.counterfactual_em, args.base_em):
        if not path.is_file():
            raise FileNotFoundError(path)
    raw_paths = [Path(path) for path in sorted(glob.glob(args.raw_glob))]
    if not raw_paths:
        raise FileNotFoundError(f"No raw shards matched: {args.raw_glob}")
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Output must not overwrite the source dataset")

    base_em_records: list[dict[str, Any]] = []
    base_em_by_question: dict[str, list[list[bool]]] = defaultdict(list)
    with args.base_em.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            question = str(record["question"]).strip()
            em_by_k = [bool(value) for value in record["em_by_k"]]
            base_em_records.append({"question": question, "em_by_k": em_by_k})
            base_em_by_question[question].append(em_by_k)

    detail_by_key: dict[tuple[int, int, str, int], list[bool]] = defaultdict(list)
    with args.counterfactual_em.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            key = (
                int(record["question_index"]),
                int(record["depth"]),
                str(record["prefix_type"]),
                int(record["prefix_source_index"]),
            )
            detail_by_key[key].append(bool(record["EM_with_retrieval"]))

    # Count final counterfactual rows first because raw shards contain additional
    # generated branches that were not sampled into the 70,433-row train file.
    selected_counterfactual: Counter[tuple[str, int, str]] = Counter()
    before_depth: Counter[int] = Counter()
    before_prefix: Counter[str] = Counter()
    with args.input.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            depth = int(record["depth"])
            prefix_type = str(record["prefix_type"])
            before_depth[depth] += 1
            before_prefix[prefix_type] += 1
            if prefix_type != "base":
                selected_counterfactual[(record["query"], depth, prefix_type)] += 1

    remaining_selected = selected_counterfactual.copy()
    damaged_counterfactual: Counter[tuple[str, int, str]] = Counter()
    mapped_counterfactual = 0
    missing_detail = 0
    for raw_path in raw_paths:
        with raw_path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                depth = int(record["depth"])
                prefix_type = str(record["prefix_type"])
                selector_key = (record["prompt_standard"], depth, prefix_type)
                if remaining_selected[selector_key] <= 0:
                    continue
                remaining_selected[selector_key] -= 1
                mapped_counterfactual += 1

                detail_key = (
                    int(record["question_index"]),
                    depth,
                    prefix_type,
                    int(record["prefix_source_index"]),
                )
                if not detail_by_key[detail_key]:
                    missing_detail += 1
                    continue
                after = detail_by_key[detail_key].pop(0)
                if depth <= 1:
                    continue
                question_index = int(record["question_index"])
                raw_question = str(record["question"]).strip()
                base_record = base_em_records[question_index]
                if raw_question != base_record["question"]:
                    raise ValueError(
                        f"Question index {question_index} does not match the base EM file"
                    )
                before = base_record["em_by_k"][depth - 2]
                if before and not after:
                    damaged_counterfactual[selector_key] += 1

    unmatched_counterfactual = sum(remaining_selected.values())
    if unmatched_counterfactual or missing_detail:
        raise ValueError(
            "Counterfactual EM mapping is incomplete: "
            f"unmatched={unmatched_counterfactual}, missing_detail={missing_detail}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    removed_by_depth: Counter[int] = Counter()
    removed_by_prefix: Counter[str] = Counter()
    after_depth: Counter[int] = Counter()
    after_prefix: Counter[str] = Counter()
    input_rows = 0
    output_rows = 0

    with (
        args.input.open(encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8") as destination,
    ):
        for line in source:
            record: dict[str, Any] = json.loads(line)
            input_rows += 1
            depth = int(record["depth"])
            prefix_type = str(record["prefix_type"])
            remove = False

            if prefix_type == "base" and depth > 1:
                question = str(record["query"]).split("### Input:\n")[-1].strip()
                damage_flags = {
                    em_by_k[depth - 2] and not em_by_k[depth - 1]
                    for em_by_k in base_em_by_question[question]
                }
                if len(damage_flags) != 1:
                    raise ValueError(
                        f"Duplicate question has conflicting damage labels: {question}"
                    )
                remove = damage_flags.pop()
            elif prefix_type != "base":
                selector_key = (record["query"], depth, prefix_type)
                if damaged_counterfactual[selector_key] > 0:
                    damaged_counterfactual[selector_key] -= 1
                    remove = True

            if remove:
                removed_by_depth[depth] += 1
                removed_by_prefix[prefix_type] += 1
                continue

            destination.write(line)
            output_rows += 1
            after_depth[depth] += 1
            after_prefix[prefix_type] += 1

    unresolved_damage = sum(damaged_counterfactual.values())
    if unresolved_damage:
        raise ValueError(f"Failed to remove {unresolved_damage} mapped damage rows")
    removed_rows = input_rows - output_rows
    if removed_rows != 5342:
        raise ValueError(f"Expected to remove 5342 rows, observed {removed_rows}")

    report = {
        "input": str(args.input),
        "output": str(args.output),
        "input_rows": input_rows,
        "removed_true_to_false_rows": removed_rows,
        "output_rows": output_rows,
        "mapped_counterfactual_rows": mapped_counterfactual,
        "before_depth": dict(sorted(before_depth.items())),
        "after_depth": dict(sorted(after_depth.items())),
        "removed_by_depth": dict(sorted(removed_by_depth.items())),
        "before_prefix_type": dict(sorted(before_prefix.items())),
        "after_prefix_type": dict(sorted(after_prefix.items())),
        "removed_by_prefix_type": dict(sorted(removed_by_prefix.items())),
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
