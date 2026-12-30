import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .common import DEPTHS, DOCS, SCALE, SEED, STOP, Row, prompt

Key = tuple[int, int]


def training_row(record: Row, state: Row, rng: random.Random) -> Row:
    docs = record["docs"]
    prefix = state["prefix"]
    values = {int(i): v for i, v in state["miv"].items()}
    if set(values) != set(range(len(docs))) - set(prefix) or len(values) < DOCS:
        raise ValueError("MIV pool does not match the remaining candidates")
    best = max(values, key=values.__getitem__)
    chosen = [best] + rng.sample([i for i in values if i != best], DOCS - 1)
    passages = [f"{docs[i]['title']}\n{docs[i]['text']}" for i in chosen] + [STOP]
    scores = [math.asinh(values[i] / SCALE) for i in chosen] + [0.0]
    return dict(
        question=record["question"],
        depth=len(prefix),
        kind=state["kind"],
        query=prompt(record["question"], [docs[i] for i in prefix]),
        passages=passages,
        scores=scores,
    )


def build(source: Path, target: Path) -> None:
    if source.resolve() == target.resolve():
        raise ValueError("Input and output must differ")
    rng = random.Random(SEED)
    strata: dict[tuple[int, bool, bool], list[Key]] = defaultdict(list)
    damage = set()
    counts: Counter[str] = Counter()
    with source.open(encoding="utf-8") as data:
        for index, line in enumerate(data):
            record = json.loads(line)
            if record["index"] != index:
                raise ValueError(f"Missing or duplicated trajectory at {index}")
            stopped = False
            for j, state in enumerate(record["states"]):
                depth = len(state["prefix"])
                greedy = state["kind"] == "greedy"
                counts[state["kind"]] += 1
                if greedy:
                    if stopped:
                        continue
                    stopped = depth > 0 and state["stop"]
                    if state["conflict"] and rng.random() >= 0.25:
                        continue
                key = (index, j)
                strata[depth, greedy, state["stop"]].append(key)
                if state["damage"]:
                    damage.add(key)

    keep: set[Key] = set()
    for depth in range(DEPTHS):
        go = strata[depth, True, False]
        stop = strata[depth, True, True]
        if depth == 0:
            go = rng.sample(go, min(len(go), 8500))
            stop = rng.sample(stop, min(len(stop), 1500))
        else:
            stop = rng.sample(stop, min(len(stop), round(3 * len(go) / 7)))
        counts["greedy_kept"] += len(go) + len(stop)
        extra = strata[depth, False, False]
        extra_stop = strata[depth, False, True]
        quota = max(0, round(3 * (len(go) + len(extra)) / 7) - len(stop))
        extra_stop = rng.sample(extra_stop, min(len(extra_stop), quota))
        counts["counterfactual_kept"] += len(extra) + len(extra_stop)
        positive = [k for k in go + extra if k not in damage]
        negative = [k for k in stop + extra_stop if k not in damage]
        size = len(positive) + len(negative)
        counts["removed"] += len(go) + len(stop) + len(extra) + len(extra_stop) - size
        counts["filtered"] += size
        if size == 0:
            continue
        n = min(size, 10000)
        n_stop = round(n * len(negative) / size)
        keep.update(rng.sample(negative, n_stop))
        keep.update(rng.sample(positive, n - n_stop))
        counts[f"depth_{depth}"] = n

    if not keep:
        raise ValueError("No training states")
    questions = set()
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        source.open(encoding="utf-8") as data,
        target.open("x", encoding="utf-8") as out,
    ):
        for index, line in enumerate(data):
            record = json.loads(line)
            for j, state in enumerate(record["states"]):
                if (index, j) in keep:
                    questions.add(record["question"])
                    row = training_row(record, state, rng)
                    out.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
    print(json.dumps(dict(counts, total=len(keep), questions=len(questions)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.input, args.output)
