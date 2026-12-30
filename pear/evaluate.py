import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import DEPTHS, TASKS, TEACHER, generate, metrics, prompt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", default=TEACHER)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    args.output.mkdir(parents=True, exist_ok=True)
    n = hits = total_docs = 0
    total_f1 = 0.0
    with (
        args.input.open(encoding="utf-8") as source,
        (args.output / "predictions.jsonl").open("x", encoding="utf-8") as out,
    ):
        while lines := list(islice(source, 8)):
            batch = [json.loads(line) for line in lines]
            if not all(1 <= len(row["ctxs"]) <= DEPTHS for row in batch):
                raise ValueError("Expected one to five selected documents")
            queries = [
                prompt(row["question"], row["ctxs"], generation=True) for row in batch
            ]
            for row, pred in zip(
                batch, generate(model, tokenizer, queries), strict=True
            ):
                em, f1 = metrics(pred, row["answers"])
                total_docs += len(row["ctxs"])
                hits += em
                total_f1 += f1
                n += 1
                out.write(
                    json.dumps(
                        dict(row, prediction=pred, em=em, f1=f1), ensure_ascii=False
                    )
                    + "\n"
                )
    if not n:
        raise ValueError("Empty evaluation file")
    result = dict(
        task=args.task,
        model=args.model,
        count=n,
        EM=100 * hits / n,
        F1=100 * total_f1 / n,
        Avg=50 * (hits + total_f1) / n,
        Docs=total_docs / n,
    )
    summary = json.dumps(result, indent=2)
    (args.output / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
