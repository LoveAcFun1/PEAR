import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import (
    DEPTHS,
    STOP,
    Row,
    encode_pairs,
    prompt,
    read_pool,
    selector_revision,
)


@torch.inference_mode()
def select(model: Any, tokenizer: Any, row: Row) -> Row:
    remaining = list(enumerate(row["ctxs"]))
    selected: list[Row] = []
    trace = []
    for depth in range(DEPTHS):
        query = prompt(row["question"], selected)
        passages = [f"{doc['title']}\n{doc['text']}" for _, doc in remaining]
        if depth:
            passages.append(STOP)
        pairs = encode_pairs(tokenizer, query, passages)
        logits = []
        for start in range(0, len(pairs), 4):
            batch = tokenizer.pad(
                pairs[start : start + 4],
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
                verbose=False,
            )
            logits.append(
                model(**batch.to(model.device), return_dict=True).logits.flatten()
            )
        scores = torch.cat(logits).float().tolist()
        if len(scores) != len(passages):
            raise ValueError("Expected one logit per candidate")
        best = max(range(len(remaining)), key=scores.__getitem__)
        stop = scores[-1] if depth else None
        terminate = stop is not None and stop > scores[best]
        trace.append(
            dict(
                depth=depth,
                action="STOP" if terminate else "ADD",
                index=remaining[best][0],
                best_score=scores[best],
                stop_score=stop,
            )
        )
        if terminate:
            break
        selected.append(remaining.pop(best)[1])
    return dict(
        question=row["question"], answers=row["answers"], ctxs=selected, trace=trace
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    revision = selector_revision(args.model)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=revision, trust_remote_code=True
    )
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            args.model,
            revision=revision,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        .to("cuda")
        .eval()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for row in read_pool(args.input):
            result = select(model, tokenizer, row)
            out.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
