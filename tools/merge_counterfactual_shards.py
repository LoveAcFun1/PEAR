#!/usr/bin/env python3
"""Merge four independently balanced selector shards without duplicating base rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse base, shard, output, and report paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Write the base once, append shard additions, and audit depth distributions."""
    args = parse_args()
    base_lines = sum(1 for line in args.base.open(encoding="utf-8") if line.strip())
    counts: Counter[tuple[int, str]] = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        with args.base.open(encoding="utf-8") as base_file:
            for line in base_file:
                output_file.write(line)
        for shard in args.shards:
            with shard.open(encoding="utf-8") as shard_file:
                for line_index, line in enumerate(shard_file):
                    if line_index < base_lines:
                        continue
                    record = json.loads(line)
                    depth = int(record["depth"])
                    action = (
                        "stop" if record["pos"][0].startswith("[STOP]") else "continue"
                    )
                    counts[(depth, action)] += 1
                    output_file.write(line)
    report = {
        "base_lines": base_lines,
        "shards": [str(path) for path in args.shards],
        "added_by_depth_action": {
            f"depth{depth}:{action}": count
            for (depth, action), count in sorted(counts.items())
        },
        "added_total": sum(counts.values()),
        "final_lines": base_lines + sum(counts.values()),
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
