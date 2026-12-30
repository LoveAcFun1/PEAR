import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .common import (
    DEPTHS,
    POOL,
    SEED,
    TEACHER,
    Row,
    chat,
    generate,
    metrics,
    prompt,
    read_pool,
)


@torch.inference_mode()
def answer_nll(
    model: Any, tokenizer: Any, queries: list[str], answer: str
) -> list[float]:
    targets = tokenizer.encode(answer, add_special_tokens=False)
    if not targets:
        raise ValueError("Reference answer contains no tokens")
    labels = torch.tensor(targets, device=model.device)
    losses = []
    for start in range(0, len(queries), 4):
        prompts = [chat(tokenizer, q) for q in queries[start : start + 4]]
        rows = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        batch = tokenizer.pad(
            [{"input_ids": ids + targets} for ids in rows],
            padding=True,
            return_tensors="pt",
            verbose=False,
        ).to(model.device)
        hidden = model.model(
            **batch, use_cache=False, return_dict=True
        ).last_hidden_state
        logits = model.get_output_embeddings()(
            hidden[:, -len(targets) - 1 : -1]
        ).float()
        loss = F.cross_entropy(
            logits.transpose(1, 2), labels.expand(len(rows), -1), reduction="none"
        ).mean(1)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite reference NLL")
        losses.extend(loss.tolist())
    return losses


def trajectory(model: Any, tokenizer: Any, row: Row, index: int) -> list[Row]:
    question, answers, docs = row["question"], row["answers"], row["ctxs"]
    if not isinstance(answers, list) or not answers or not isinstance(answers[0], str):
        raise ValueError(f"Invalid reference answers at index {index}")
    states: list[Row] = []
    greedy: list[int] = []
    base = answer_nll(model, tokenizer, [prompt(question, [])], answers[0])[0]
    em_prompts = []
    for depth in range(DEPTHS):
        prefix = greedy.copy()
        remaining = [i for i in range(POOL) if i not in prefix]
        evidence = [docs[i] for i in prefix]
        queries = [prompt(question, evidence + [docs[i]]) for i in remaining]
        losses = answer_nll(model, tokenizer, queries, answers[0])
        gains = {i: base - loss for i, loss in zip(remaining, losses, strict=True)}
        ranked = sorted(remaining, key=gains.__getitem__, reverse=True)
        best = ranked[0]
        states.append(
            dict(prefix=prefix, kind="greedy", miv=gains, stop=gains[best] <= 0)
        )
        greedy.append(best)
        base = losses[remaining.index(best)]
        em_prompts.append(queries[remaining.index(best)])
        if depth == DEPTHS - 1:
            continue
        rng = random.Random(f"{SEED}:{index}:{depth}")
        u = rng.random()
        if u < 0.30:
            kind, choices = "hard", ranked[1:5]
        elif u < 0.50:
            kind = "interfering"
            choices = [i for i in remaining if gains[i] < 0 and i != best]
        else:
            continue
        if not choices:
            continue
        alternative = rng.choice(choices)
        branch = prefix + [alternative]
        branch_docs = evidence + [docs[alternative]]
        branch_pool = [i for i in remaining if i != alternative]
        branch_loss = losses[remaining.index(alternative)]
        branch_nll = answer_nll(
            model,
            tokenizer,
            [prompt(question, branch_docs + [docs[i]]) for i in branch_pool],
            answers[0],
        )
        values = {
            i: branch_loss - nll for i, nll in zip(branch_pool, branch_nll, strict=True)
        }
        states.append(
            dict(prefix=branch, kind=kind, miv=values, stop=max(values.values()) <= 0)
        )
        em_prompts.append(queries[remaining.index(alternative)])
    em = [metrics(pred, answers)[0] for pred in generate(model, tokenizer, em_prompts)]
    greedy_em = [
        v for state, v in zip(states, em, strict=True) if state["kind"] == "greedy"
    ]
    for state, value in zip(states, em, strict=True):
        depth = len(state["prefix"])
        state["damage"] = (
            depth >= 2
            and greedy_em[depth - 2] == 1
            and (greedy_em[depth - 1] if state["kind"] == "greedy" else value) == 0
        )
        state["conflict"] = (
            state["kind"] == "greedy"
            and depth > 0
            and greedy_em[depth - 1] != value
            and state["stop"] == bool(value)
        )
    return states


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", default=TEACHER)
    args = parser.parse_args()
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16
    )
    model.requires_grad_(False).to("cuda").eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for index, row in enumerate(read_pool(args.input)):
            record = dict(
                index=index,
                question=row["question"],
                docs=row["ctxs"],
                states=trajectory(model, tokenizer, row, index),
            )
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if (index + 1) % 100 == 0:
                out.flush()
                print(index + 1, flush=True)


if __name__ == "__main__":
    main()
