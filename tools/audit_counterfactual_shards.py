#!/usr/bin/env python3
"""Audit live counterfactual shard checkpoints against construction invariants."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


def main() -> None:
    """Validate ranges, uniqueness, depth, ranks, Gains, and candidate counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    bounds = [(0, 7104), (7104, 14208), (14208, 21312), (21312, 28416)]
    seen: set[tuple[int, int]] = set()
    errors: Counter[str] = Counter()
    summaries: list[dict[str, object]] = []
    for shard_id, (path, (start, end)) in enumerate(
        zip(args.shards, bounds, strict=True)
    ):
        counts: Counter[str] = Counter()
        indices: list[int] = []
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                record = json.loads(line)
                question_index = int(record["question_index"])
                depth = int(record["depth"])
                indices.append(question_index)
                counts[f"depth{depth}"] += 1
                counts[str(record["prefix_type"])] += 1
                key = (question_index, depth)
                if key in seen:
                    errors["duplicate_question_depth"] += 1
                seen.add(key)
                if not start <= question_index < end:
                    errors["outside_shard_range"] += 1
                prompt_depth = len(
                    re.findall(r"Passage #\d+  title:", record["prompt_standard"])
                )
                if prompt_depth != depth:
                    errors["prompt_depth_mismatch"] += 1
                if len(record["passages"]) != 25 - depth:
                    errors["candidate_count_mismatch"] += 1
                gains = [
                    float(item["necessity_factors"]) for item in record["passages"]
                ]
                if not all(math.isfinite(gain) for gain in gains):
                    errors["nonfinite_candidate_gain"] += 1
                branch_gain = float(record["branch_document_gain"])
                if (
                    record["prefix_type"] == "harmful_negative"
                    and not branch_gain < -0.01
                ):
                    errors["harmful_threshold_violation"] += 1
                rank = record.get("branch_document_rank")
                if record["prefix_type"] == "hard_top2_top5" and rank is not None:
                    counts["hard_rank_audited"] += 1
                    if not 2 <= int(rank) <= 5:
                        errors["hard_rank_violation"] += 1
                elif record["prefix_type"] == "hard_top2_top5":
                    counts["legacy_without_rank_field"] += 1
        summaries.append(
            {
                "shard": shard_id,
                "rows": len(indices),
                "min_question_index": min(indices) if indices else None,
                "max_question_index": max(indices) if indices else None,
                "counts": dict(sorted(counts.items())),
            }
        )
    print(
        json.dumps(
            {"summaries": summaries, "errors": dict(errors)},
            ensure_ascii=False,
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
