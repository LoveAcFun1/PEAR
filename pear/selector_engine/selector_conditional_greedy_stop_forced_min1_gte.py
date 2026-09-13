#!/usr/bin/env python3
"""Score STOP at every depth while forcing one document at depth zero."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from llm_supervision.construct_conditional_at import build_retrieval_prompt
from rag_workflow.prompts import INSTRUCTION_PROMPT, TASK_INST
from selector_engine.common import SimpleTokenizer, has_answer


# 必须与 data2selector_conditional.py 中用于训练的 STOP 文本逐字一致。
STOP_PASSAGE = (
    "[STOP]\nThe current evidence is sufficient; do not add another document."
)


class ConditionalReranker:
    """Score conditional query-candidate pairs with training-aligned truncation."""

    def __init__(
        self,
        model_path: Path,
        device: str,
        query_max_length: int,
        passage_max_length: int,
        batch_size: int,
    ) -> None:
        self.device = torch.device(device)
        self.query_max_length = query_max_length
        self.passage_max_length = passage_max_length
        self.max_length = query_max_length + passage_max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        ).to(self.device)
        self.model.eval()

        model_limit = int(self.model.config.max_position_embeddings)
        if self.max_length > model_limit:
            raise ValueError(
                f"query_max_length + passage_max_length = {self.max_length}，"
                f"超过模型位置编码上限 {model_limit}。"
            )

    @torch.inference_mode()
    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return one raw reranker logit for every query-candidate pair."""
        scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch_pairs = pairs[start : start + self.batch_size]
            encoded_pairs: list[dict[str, list[int]]] = []
            for query, passage in batch_pairs:
                # 训练时 query 保留尾部，以保住提示末尾的 Instruction 和问题。
                query_ids = self.tokenizer(
                    query,
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False,
                )["input_ids"][-self.query_max_length :]

                # 候选文档与训练时一致，保留标题及正文开头。
                passage_ids = self.tokenizer(
                    passage,
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False,
                )["input_ids"][: self.passage_max_length]
                encoded_pairs.append(
                    self.tokenizer.prepare_for_model(
                        query_ids,
                        passage_ids,
                        truncation="only_second",
                        max_length=self.max_length,
                        padding=False,
                    )
                )

            model_inputs = self.tokenizer.pad(
                encoded_pairs,
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to(self.device)
            if model_inputs["input_ids"].shape[1] > self.max_length:
                raise ValueError(
                    f"分词后的 batch 长度为 {model_inputs['input_ids'].shape[1]}，"
                    f"超过配置上限 {self.max_length}。"
                )
            logits = self.model(**model_inputs, return_dict=True).logits.reshape(-1)
            scores.extend(float(score) for score in logits.float().cpu())
        return scores


def load_data(path: Path, max_items: int | None) -> list[dict[str, Any]]:
    """Load JSON or JSONL retrieval data and optionally keep a prefix."""
    if path.suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                rows.append(json.loads(line))
                if max_items is not None and len(rows) == max_items:
                    break
        return rows
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, list):
            raise ValueError("JSON 输入的顶层结构必须是列表。")
        return data if max_items is None else data[:max_items]
    raise ValueError("输入文件必须是 .json 或 .jsonl。")


def main() -> None:
    """Select zero to max_documents from a fixed retrieval candidate pool."""
    parser = argparse.ArgumentParser(
        description="使用条件 Selector 逐步选择文档，并由显式 STOP 动态停止。"
    )
    parser.add_argument("--model_name_or_path", type=Path, required=True)
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--task", default="HotpotQA")
    parser.add_argument("--candidate_pool_size", type=int, default=105)
    parser.add_argument("--max_documents", type=int, default=5)
    parser.add_argument("--query_max_length", type=int, default=344)
    parser.add_argument("--passage_max_length", type=int, default=168)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--max_items",
        type=int,
        default=None,
        help="仅处理输入前 N 条，主要用于快速验证；默认处理全部数据。",
    )
    args = parser.parse_args()

    if not args.model_name_or_path.is_dir():
        raise FileNotFoundError(f"Selector 模型不存在：{args.model_name_or_path}")
    if not args.data_path.is_file():
        raise FileNotFoundError(f"输入数据不存在：{args.data_path}")
    if args.task not in TASK_INST:
        raise ValueError(f"不支持的任务：{args.task}")
    if args.candidate_pool_size < 1:
        raise ValueError("candidate_pool_size 至少为 1。")
    if args.max_documents < 1:
        raise ValueError("max_documents 至少为 1。")
    if args.batch_size < 1:
        raise ValueError("batch_size 至少为 1。")
    if args.max_items is not None and args.max_items < 1:
        raise ValueError("max_items 必须大于 0。")

    data = load_data(args.data_path, args.max_items)
    if not data:
        raise ValueError("输入数据为空。")

    # 与旧推理对齐：候选准备阶段给出100篇检索文档和5篇内部知识，
    # 本阶段按位置维护这105篇候选，不按 title/text 去重。
    states: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        if "question" not in item or "ctxs" not in item:
            raise KeyError(f"第 {index} 条缺少 question 或 ctxs。")
        if not isinstance(item["ctxs"], list) or not item["ctxs"]:
            raise ValueError(f"第 {index} 条没有候选文档。")
        candidates = list(item["ctxs"][: args.candidate_pool_size])
        for candidate_index, candidate in enumerate(candidates):
            if "title" not in candidate or "text" not in candidate:
                raise KeyError(
                    f"第 {index} 条候选 {candidate_index} 缺少 title 或 text。"
                )
        states.append(
            {
                "selected": [],
                "remaining": candidates,
                "initial_candidate_count": len(candidates),
                "trace": [],
                "stopped": False,
                "stop_reason": None,
            }
        )

    reranker = ConditionalReranker(
        args.model_name_or_path,
        args.device,
        args.query_max_length,
        args.passage_max_length,
        args.batch_size,
    )

    for depth in tqdm(range(args.max_documents), desc="条件化贪心选择"):
        pairs: list[tuple[str, str]] = []
        active_indices: list[int] = []
        candidate_counts: list[int] = []

        for item_index, (item, state) in enumerate(zip(data, states, strict=True)):
            if state["stopped"]:
                continue
            selected = state["selected"]
            remaining = state["remaining"]
            if not remaining:
                state["stopped"] = True
                state["stop_reason"] = "no_remaining_candidates"
                continue

            if selected:
                query = build_retrieval_prompt(item["question"], selected, args.task)
            else:
                query = INSTRUCTION_PROMPT["Instruction_Without_Retrieval"].format_map(
                    {"instruction": TASK_INST[args.task], "input": item["question"]}
                )

            for candidate in remaining:
                pairs.append((query, f"{candidate['title']}\n{candidate['text']}"))
            # STOP is scored at every depth. A depth-zero STOP win is overridden
            # after scoring so inference still selects at least one document.
            pairs.append((query, STOP_PASSAGE))
            active_indices.append(item_index)
            candidate_counts.append(len(remaining) + 1)

        if not active_indices:
            break

        all_scores = reranker.score(pairs)
        score_cursor = 0
        for item_index, candidate_count in zip(
            active_indices,
            candidate_counts,
            strict=True,
        ):
            state = states[item_index]
            step_scores = all_scores[score_cursor : score_cursor + candidate_count]
            score_cursor += candidate_count
            best_index = max(range(candidate_count), key=step_scores.__getitem__)
            stop_index = candidate_count - 1

            if depth > 0 and best_index == stop_index:
                state["stopped"] = True
                state["stop_reason"] = "selector_stop"
                state["trace"].append(
                    {
                        "depth": depth,
                        "action": "STOP",
                        "score": step_scores[stop_index],
                        "best_document_score": max(step_scores[:-1]),
                    }
                )
                continue

            forced_document_after_stop = depth == 0 and best_index == stop_index
            if forced_document_after_stop:
                best_index = max(
                    range(stop_index),
                    key=step_scores.__getitem__,
                )

            selected_document = state["remaining"].pop(best_index)
            state["selected"].append(selected_document)
            state["trace"].append(
                {
                    "depth": depth,
                    "action": "ADD",
                    "selected_candidate_index": best_index,
                    "title": selected_document["title"],
                    "score": step_scores[best_index],
                    "stop_score": step_scores[stop_index],
                    "forced_document_after_stop": forced_document_after_stop,
                }
            )

    selected_count_distribution: dict[int, int] = {}
    answer_tokenizer = SimpleTokenizer()
    for item, state in zip(data, states, strict=True):
        if not state["stopped"]:
            state["stop_reason"] = "max_documents"
        # 旧 selector_gainRag 在写出前重新计算 hasanswer。内部生成文档原本没有
        # 该字段；这里对缺失项使用完全相同的 answer matching 实现补齐，确保
        # 原 rag_generation 的 Recall 统计能够直接读取动态长度 ctxs。
        for selected_document in state["selected"]:
            if "hasanswer" not in selected_document:
                selected_document["hasanswer"] = has_answer(
                    item["answers"],
                    selected_document["text"],
                    answer_tokenizer,
                )
        item["ctxs"] = state["selected"]
        item["conditional_selection"] = {
            "selected_count": len(state["selected"]),
            "stopped": state["stopped"],
            "stop_reason": state["stop_reason"],
            "candidate_pool_size": state["initial_candidate_count"],
            "trace": state["trace"],
        }
        count = len(state["selected"])
        selected_count_distribution[count] = (
            selected_count_distribution.get(count, 0) + 1
        )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as file:
        for item in data:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"已保存：{args.output_path}")
    print(f"文档数量分布：{dict(sorted(selected_count_distribution.items()))}")


if __name__ == "__main__":
    main()
