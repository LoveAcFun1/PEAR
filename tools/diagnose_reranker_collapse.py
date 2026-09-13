#!/usr/bin/env python3
"""Measure whether a trained cross-encoder still distinguishes different inputs."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    """Load one checkpoint and write logit and CLS diversity diagnostics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not args.model.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {args.model}")

    pairs = [
        ("What is the capital of France?", "Paris is the capital of France."),
        ("What is the capital of France?", "Bananas are yellow fruit."),
        ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet."),
        ("Who wrote Hamlet?", "Tokyo is in Japan."),
        ("Where was Albert Einstein born?", "Albert Einstein was born in Ulm."),
        ("Where was Albert Einstein born?", "The Pacific Ocean is very large."),
    ]
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
    )
    encoded = tokenizer(
        [query for query, _ in pairs],
        [passage for _, passage in pairs],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device)
    model.eval()

    with torch.inference_mode():
        logits = model(**encoded, return_dict=True).logits.reshape(-1).float()
        encoder = getattr(model, model.base_model_prefix)
        cls_vectors = (
            encoder(**encoded, return_dict=True).last_hidden_state[:, 0].float()
        )

    result = {
        "model": str(args.model),
        "dtype": "float32",
        "probe_count": len(pairs),
        "scores": [float(score) for score in logits.cpu()],
        "score_std": float(logits.std(unbiased=False).cpu()),
        "score_range": float((logits.max() - logits.min()).cpu()),
        "cls_across_inputs_mean_std": float(
            cls_vectors.std(dim=0, unbiased=False).mean().cpu()
        ),
        "collapsed": bool(
            (logits.max() - logits.min()).item() < 1e-4
            or cls_vectors.std(dim=0, unbiased=False).mean().item() < 1e-5
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
