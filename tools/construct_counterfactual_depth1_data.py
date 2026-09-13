#!/usr/bin/env python3
"""Add one-step counterfactual states along a teacher-greedy trajectory."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "pear"))

from llm_supervision.construct_conditional_at import (
    build_retrieval_prompt,
    compute_answer_nll,
)


STOP_PASSAGE = (
    "[STOP]\nThe current evidence is sufficient; do not add another document."
)


def parse_args() -> argparse.Namespace:
    """Parse generation, checkpoint, and final dataset paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base-selector-data", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--final-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--error-log", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--task", default="HotpotQA")
    parser.add_argument("--lm-type", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--state-chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--hard-rate", type=float, default=0.30)
    parser.add_argument("--harmful-rate", type=float, default=0.20)
    parser.add_argument("--harmful-gain-threshold", type=float, default=-0.01)
    parser.add_argument("--stop-threshold", type=float, default=0.01)
    parser.add_argument("--stop-ratio", type=float, default=0.30)
    parser.add_argument("--gain-scale", type=float, default=0.5)
    parser.add_argument("--max-branches", type=int, default=-1)
    parser.add_argument("--candidate-pool-size", type=int, default=-1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=-1)
    return parser.parse_args()


def stable_unit_interval(question: str, seed: int, salt: str) -> float:
    """Return a deterministic pseudo-random value in the half-open unit interval."""
    payload = f"{seed}\0{salt}\0{question}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64


def passage_identity(passage: dict[str, Any]) -> tuple[str, str]:
    """Identify the same document across adjacent trajectory states."""
    return str(passage.get("title", "")), str(passage.get("text", ""))


def recover_greedy_prefixes(
    trajectory: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Recover ordered teacher-Top1 prefixes from shrinking candidate pools."""
    prefixes: list[list[dict[str, Any]]] = [[]]
    current_prefix: list[dict[str, Any]] = []
    for depth in range(len(trajectory) - 1):
        remaining = Counter(
            passage_identity(passage) for passage in trajectory[depth + 1]["passages"]
        )
        removed: list[dict[str, Any]] = []
        for passage in trajectory[depth]["passages"]:
            identity = passage_identity(passage)
            if remaining[identity]:
                remaining[identity] -= 1
            else:
                removed.append(passage)
        if len(removed) != 1:
            raise ValueError(
                f"Depth {depth} removed {len(removed)} documents instead of one."
            )
        current_prefix = [*current_prefix, removed[0]]
        prefixes.append(current_prefix)
    return prefixes


def process_chunk(
    branches: list[dict[str, Any]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
    output_file: Any,
) -> Counter[str]:
    """Compute all conditional Gains for a small batch of alternative prefixes."""
    current_prompts = [branch["current_prompt"] for branch in branches]
    answers = [branch["answer"] for branch in branches]
    current_losses = compute_answer_nll(
        model,
        tokenizer,
        current_prompts,
        answers,
        args.lm_type,
        args.batch_size,
        "计算替代前缀答案NLL",
        allow_nonfinite=True,
        error_log_path=str(args.error_log),
    )

    candidate_prompts: list[str] = []
    candidate_answers: list[str] = []
    candidate_counts: list[int] = []
    for branch in branches:
        candidates = branch["candidates"]
        candidate_counts.append(len(candidates))
        for candidate in candidates:
            candidate_prompts.append(
                build_retrieval_prompt(
                    branch["question"],
                    [*branch["evidence"], candidate],
                    args.task,
                )
            )
            candidate_answers.append(branch["answer"])
    candidate_losses = compute_answer_nll(
        model,
        tokenizer,
        candidate_prompts,
        candidate_answers,
        args.lm_type,
        args.batch_size,
        "计算替代前缀+候选答案NLL",
        allow_nonfinite=True,
        error_log_path=str(args.error_log),
    )

    counts: Counter[str] = Counter()
    cursor = 0
    for branch, current_loss, count in zip(
        branches,
        current_losses,
        candidate_counts,
        strict=True,
    ):
        losses = candidate_losses[cursor : cursor + count]
        prompts = candidate_prompts[cursor : cursor + count]
        cursor += count
        if not math.isfinite(current_loss):
            counts["skipped_nonfinite_prefix"] += 1
            continue
        passages: list[dict[str, Any]] = []
        for candidate, prompt, candidate_loss in zip(
            branch["candidates"],
            prompts,
            losses,
            strict=True,
        ):
            if not math.isfinite(candidate_loss):
                continue
            passages.append(
                {
                    "title": candidate.get("title", ""),
                    "text": candidate.get("text", ""),
                    "has_answer": candidate.get("has_answer"),
                    "retrieval_score": candidate.get("retrieval_score"),
                    "prompt_retrieved": prompt,
                    "EM_with_retrieval": None,
                    "F1_with_retrieval": None,
                    "PPL_CD": None,
                    "necessity_factors": current_loss - candidate_loss,
                    "gradient_CD": None,
                    "grad_mass": None,
                }
            )
        if not passages:
            counts["skipped_no_finite_candidate"] += 1
            continue
        raw_record = {
            "question_index": branch["question_index"],
            "question": branch["question"],
            "answers": [branch["answer"]],
            "prompt_standard": branch["current_prompt"],
            "passages": passages,
            "prefix_type": branch["prefix_type"],
            "depth": branch["depth"],
            "prefix_source_index": branch["prefix_source_index"],
            "branch_document_rank": branch["prefix_rank"],
            "branch_document_gain": branch["prefix_gain"],
        }
        output_file.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
        output_file.flush()
        counts[f"written_{branch['prefix_type']}"] += 1
    if cursor != len(candidate_losses):
        raise RuntimeError("Candidate losses are not aligned with branch states.")
    return counts


def main() -> None:
    """Generate alternative states, balance their STOP actions, and merge them."""
    args = parse_args()
    if args.hard_rate < 0 or args.harmful_rate < 0:
        raise ValueError("Branch rates must be non-negative.")
    if args.hard_rate + args.harmful_rate > 1.0:
        raise ValueError("The hard and harmful cohorts must be disjoint.")
    if not 0.0 < args.stop_ratio < 1.0:
        raise ValueError("stop-ratio must be between zero and one.")
    sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))
    from data2selector_conditional import extract_gains, iter_trajectories, passage_text

    for path in (args.input, args.base_selector_data, args.model_path):
        if not path.exists():
            raise FileNotFoundError(path)
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.error_log.parent.mkdir(parents=True, exist_ok=True)

    completed_states: set[tuple[int, int]] = set()
    if args.raw_output.exists():
        with args.raw_output.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    completed_states.add(
                        (int(record["question_index"]), int(record["depth"]))
                    )

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()

    generation_counts: Counter[str] = Counter()
    pending: list[dict[str, Any]] = []
    selected_branch_count = 0
    output_mode = "a" if args.raw_output.exists() else "w"
    with args.raw_output.open(output_mode, encoding="utf-8") as output_file:
        for question_index, trajectory in enumerate(iter_trajectories(args.input, 5)):
            if question_index < args.start_index:
                continue
            if args.end_index >= 0 and question_index >= args.end_index:
                break
            question = str(trajectory[0]["question"])
            greedy_prefixes = recover_greedy_prefixes(trajectory)
            # 目标深度1：从空状态岔出A'；目标深度4：从主轨迹
            # [A,B,C]岔出D'。每条反事实路径只扩展一步，下一层仍从主轨迹出发。
            for target_depth in range(1, len(trajectory)):
                if (question_index, target_depth) in completed_states:
                    continue
                if (
                    args.max_branches >= 0
                    and selected_branch_count >= args.max_branches
                ):
                    break
                state = trajectory[target_depth - 1]
                cohort_value = stable_unit_interval(
                    question, args.seed, f"cohort-depth-{target_depth}"
                )
                prefix_type: str | None = None
                if cohort_value < args.hard_rate:
                    prefix_type = "hard_top2_top5"
                elif cohort_value < args.hard_rate + args.harmful_rate:
                    prefix_type = "harmful_negative"
                if prefix_type is None:
                    continue

                passages = list(state["passages"])
                gains = list(extract_gains(state, target_depth - 1))
                ranked_indices = sorted(
                    range(len(passages)), key=gains.__getitem__, reverse=True
                )
                if prefix_type == "hard_top2_top5":
                    choices = ranked_indices[1:5]
                else:
                    choices = [
                        index
                        for index in range(min(10, len(passages)))
                        if gains[index] < args.harmful_gain_threshold
                        and (
                            passages[index].get("title") or passages[index].get("text")
                        )
                    ]
                    if not choices:
                        choices = [
                            index
                            for index in range(len(passages))
                            if gains[index] < args.harmful_gain_threshold
                            and (
                                passages[index].get("title")
                                or passages[index].get("text")
                            )
                        ]
                if not choices:
                    generation_counts[
                        f"depth{target_depth}:skipped_no_{prefix_type}"
                    ] += 1
                    continue
                choice_value = stable_unit_interval(
                    question, args.seed, f"{prefix_type}-depth-{target_depth}"
                )
                prefix_index = choices[
                    min(int(choice_value * len(choices)), len(choices) - 1)
                ]
                evidence = [*greedy_prefixes[target_depth - 1], passages[prefix_index]]
                candidates = [
                    passage
                    for index, passage in enumerate(passages)
                    if index != prefix_index
                ]
                if args.candidate_pool_size > 0:
                    candidates = candidates[: args.candidate_pool_size]
                pending.append(
                    {
                        "question_index": question_index,
                        "question": question,
                        "answer": str(state["answers"][0]),
                        "current_prompt": build_retrieval_prompt(
                            question, evidence, args.task
                        ),
                        "evidence": evidence,
                        "candidates": candidates,
                        "prefix_type": prefix_type,
                        "prefix_source_index": prefix_index,
                        "prefix_rank": ranked_indices.index(prefix_index) + 1,
                        "prefix_gain": gains[prefix_index],
                        "depth": target_depth,
                    }
                )
                selected_branch_count += 1
                if len(pending) >= args.state_chunk_size:
                    generation_counts.update(
                        process_chunk(pending, model, tokenizer, args, output_file)
                    )
                    pending.clear()
            if args.max_branches >= 0 and selected_branch_count >= args.max_branches:
                break
        if pending:
            generation_counts.update(
                process_chunk(pending, model, tokenizer, args, output_file)
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    base_counts = {depth: Counter() for depth in range(1, 5)}
    with args.base_selector_data.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            depth = int(record.get("depth", -1))
            if depth not in base_counts:
                continue
            if record["pos"][0] == STOP_PASSAGE:
                base_counts[depth]["stop"] += 1
            else:
                base_counts[depth]["continue"] += 1

    alternative_counts = {depth: Counter() for depth in range(1, 5)}
    with args.raw_output.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            gains = [
                float(passage["necessity_factors"]) for passage in record["passages"]
            ]
            depth = int(record["depth"])
            if max(gains) <= args.stop_threshold:
                alternative_counts[depth]["stop"] += 1
            else:
                alternative_counts[depth]["continue"] += 1
    selected_stop_counts: dict[int, int] = {}
    for depth in range(1, 5):
        desired_total_stop = round(
            args.stop_ratio
            * (base_counts[depth]["continue"] + alternative_counts[depth]["continue"])
            / (1.0 - args.stop_ratio)
        )
        selected_stop_counts[depth] = min(
            alternative_counts[depth]["stop"],
            max(0, desired_total_stop - base_counts[depth]["stop"]),
        )
    generator = random.Random(args.seed)
    selected_stop_indices = {
        depth: set(
            generator.sample(
                range(alternative_counts[depth]["stop"]),
                selected_stop_counts[depth],
            )
        )
        for depth in range(1, 5)
    }

    args.final_output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.final_output.open("w", encoding="utf-8") as output_file,
        args.base_selector_data.open("r", encoding="utf-8") as base_file,
    ):
        for line in base_file:
            output_file.write(line)
        stop_seen: Counter[int] = Counter()
        written_alternative: Counter[str] = Counter()
        with args.raw_output.open("r", encoding="utf-8") as raw_file:
            for line in raw_file:
                raw_record = json.loads(line)
                candidates = [
                    (
                        passage_text(passage),
                        float(passage["necessity_factors"]),
                    )
                    for passage in raw_record["passages"]
                ]
                is_stop = max(gain for _, gain in candidates) <= args.stop_threshold
                depth = int(raw_record["depth"])
                if is_stop:
                    should_write = stop_seen[depth] in selected_stop_indices[depth]
                    stop_seen[depth] += 1
                    if not should_write:
                        continue
                candidates.sort(key=lambda item: item[1], reverse=True)
                candidates = candidates[:24]
                candidates.append((STOP_PASSAGE, args.stop_threshold))
                candidates.sort(key=lambda item: item[1], reverse=True)
                transformed = [
                    (
                        text,
                        math.asinh((gain - args.stop_threshold) / args.gain_scale),
                    )
                    for text, gain in candidates
                ]
                selector_record = {
                    "query": raw_record["prompt_standard"],
                    "pos": [transformed[0][0]],
                    "neg": [item[0] for item in transformed[1:]],
                    "pos_scores": [transformed[0][1]],
                    "neg_scores": [item[1] for item in transformed[1:]],
                    "prompt": (
                        "Given a query A and a passage B, determine whether the passage "
                        "directly or indirectly contains an answer to the query by providing "
                        "a prediction of either 'Yes' or 'No'."
                    ),
                    "depth": depth,
                    "prefix_type": raw_record["prefix_type"],
                }
                output_file.write(
                    json.dumps(selector_record, ensure_ascii=False) + "\n"
                )
                action = "stop" if is_stop else "continue"
                written_alternative[
                    f"depth{depth}:{raw_record['prefix_type']}:{action}"
                ] += 1

    final_by_depth = {}
    for depth in range(1, 5):
        final_continue = (
            base_counts[depth]["continue"] + alternative_counts[depth]["continue"]
        )
        final_stop = base_counts[depth]["stop"] + selected_stop_counts[depth]
        final_by_depth[str(depth)] = {
            "continue": final_continue,
            "stop": final_stop,
            "stop_ratio": final_stop / max(1, final_continue + final_stop),
        }
    report = {
        "input": str(args.input),
        "base_selector_data": str(args.base_selector_data),
        "raw_output": str(args.raw_output),
        "final_output": str(args.final_output),
        "seed": args.seed,
        "cohorts": {
            "hard_top2_top5": args.hard_rate,
            "harmful_negative": args.harmful_rate,
            "unchanged_oracle_only": 1.0 - args.hard_rate - args.harmful_rate,
        },
        "generation_counts": dict(generation_counts),
        "base_by_depth": {
            str(depth): dict(base_counts[depth]) for depth in range(1, 5)
        },
        "available_alternative_by_depth": {
            str(depth): dict(alternative_counts[depth]) for depth in range(1, 5)
        },
        "selected_alternative_stop_by_depth": selected_stop_counts,
        "written_alternative": dict(written_alternative),
        "final_by_depth": final_by_depth,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
