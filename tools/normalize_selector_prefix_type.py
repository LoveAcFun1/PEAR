#!/usr/bin/env python3
"""Add a stable prefix_type field to every selector JSONL row."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    """Stream the source dataset and write a schema-consistent copy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("input and output paths must differ")

    counts: Counter[str] = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8") as input_file,
        args.output.open("w", encoding="utf-8") as output_file,
    ):
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            for key in (
                "query",
                "pos",
                "neg",
                "pos_scores",
                "neg_scores",
                "prompt",
                "depth",
            ):
                if key not in record:
                    raise KeyError(f"line {line_number} missing {key}")
            prefix_type = str(record.get("prefix_type", "base"))
            record["prefix_type"] = prefix_type
            counts[prefix_type] += 1
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": sum(counts.values()), "prefix_types": counts}))


if __name__ == "__main__":
    main()
