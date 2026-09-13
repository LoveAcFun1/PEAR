#!/usr/bin/env python3
"""Sample an equal number of selector rows per depth while preserving STOP ratios."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse dataset paths and deterministic sampling settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--per-depth", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=44)
    return parser.parse_args()


def main() -> None:
    """Use stratified reservoir sampling and write a reproducible JSONL subset."""
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.per_depth < 1:
        raise ValueError("per-depth must be positive")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("input and output paths must differ")

    counts: Counter[tuple[int, str]] = Counter()
    with args.input.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "depth" not in record or not record.get("pos"):
                raise KeyError(f"line {line_number} lacks depth or pos")
            action = "stop" if record["pos"][0].startswith("[STOP]") else "continue"
            counts[(int(record["depth"]), action)] += 1

    targets: dict[tuple[int, str], int] = {}
    for depth in sorted({depth for depth, _ in counts}):
        continue_count = counts[(depth, "continue")]
        stop_count = counts[(depth, "stop")]
        total = continue_count + stop_count
        depth_target = min(args.per_depth, total)
        stop_target = round(depth_target * stop_count / total)
        targets[(depth, "stop")] = stop_target
        targets[(depth, "continue")] = depth_target - stop_target

    # Each stratum has an independent deterministic reservoir, so input size does
    # not affect memory and the exact per-depth STOP ratio is retained.
    rng = random.Random(args.seed)
    seen: Counter[tuple[int, str]] = Counter()
    reservoirs: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    with args.input.open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            record = json.loads(line)
            depth = int(record["depth"])
            action = "stop" if record["pos"][0].startswith("[STOP]") else "continue"
            key = (depth, action)
            seen[key] += 1
            target = targets[key]
            reservoir = reservoirs[key]
            if len(reservoir) < target:
                reservoir.append(record)
                continue
            replacement = rng.randrange(seen[key])
            if replacement < target:
                reservoir[replacement] = record

    sampled: list[dict[str, Any]] = []
    sampled_counts: Counter[tuple[int, str]] = Counter()
    for key in sorted(reservoirs):
        if len(reservoirs[key]) != targets[key]:
            raise RuntimeError(f"stratum {key} did not reach its target")
        sampled.extend(reservoirs[key])
        sampled_counts[key] = len(reservoirs[key])
    rng.shuffle(sampled)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for record in sampled:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "input": str(args.input),
        "output": str(args.output),
        "seed": args.seed,
        "per_depth": args.per_depth,
        "total_sampled": len(sampled),
        "source_counts": {
            f"depth{depth}:{action}": count
            for (depth, action), count in sorted(counts.items())
        },
        "sampled_counts": {
            f"depth{depth}:{action}": count
            for (depth, action), count in sorted(sampled_counts.items())
        },
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
