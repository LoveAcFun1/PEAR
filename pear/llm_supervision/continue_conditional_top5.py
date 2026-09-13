"""复用两阶段条件 Gain 数据，继续执行贪心选择直到 Top-5。"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import ijson
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# 允许直接从 gainRAG 目录运行，并复用两阶段脚本已经验证过的 prompt 与 loss 逻辑。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_supervision.construct_conditional_at import (
    build_retrieval_prompt,
    compute_answer_nll,
)


def parse_args() -> argparse.Namespace:
    """解析续跑所需的输入、输出和模型参数。"""

    parser = argparse.ArgumentParser(
        description="读取已经完成的空→A→A+B 数据，继续贪心选择到 Top-5。"
    )
    parser.add_argument(
        "--input_path",
        required=True,
        help="已经完成两个选择阶段、格式与 data_train 一致的输入文件。",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        help="保存 Top-5 各状态监督数据的输出文件。",
    )
    parser.add_argument(
        "--model_path",
        required=True,
    )
    parser.add_argument("--lm_type", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--task", default="HotpotQA")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--error_log_path",
        required=True,
        help="逐行保存已恢复或被跳过的异常样本。",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=-1,
        help="用于验证的问题数；默认 -1 表示使用输入中的全部问题。",
    )
    parser.add_argument(
        "--completed_steps",
        type=int,
        default=2,
        help="输入文件中每题已经完成的选择阶段数；两阶段文件应设为 2。",
    )
    parser.add_argument(
        "--max_selected_documents",
        type=int,
        default=5,
        help="最终强制延续到的文档数量，默认 Top-5。",
    )
    return parser.parse_args()


def main() -> None:
    """从已有贪心状态恢复选择链，并逐层扩展到 Top-5。"""

    args = parse_args()
    if args.completed_steps < 1:
        raise ValueError("completed_steps 至少为 1")
    if args.max_selected_documents <= args.completed_steps:
        raise ValueError("max_selected_documents 必须大于 completed_steps")
    if args.batch_size < 1:
        raise ValueError("batch_size 至少为 1")
    if args.sample_size == 0 or args.sample_size < -1:
        raise ValueError("sample_size 必须为正整数或 -1")

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    error_log_path = Path(args.error_log_path)
    model_path = Path(args.model_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"两阶段输入文件不存在：{input_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"模型目录不存在：{model_path}")
    error_log_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("rb") as file:
        rows = ijson.items(file, "item", use_float=True)
        if args.sample_size == -1:
            input_rows = list(rows)
        else:
            # 测试时只流式读取前 N 个问题，不把 2.7 GB 正式文件全部载入内存。
            requested_rows = args.sample_size * args.completed_steps
            input_rows = list(itertools.islice(rows, requested_rows))
    if not isinstance(input_rows, list) or not input_rows:
        raise ValueError("输入必须是 data_train 风格的非空 JSON 列表")
    if len(input_rows) % args.completed_steps != 0:
        raise ValueError(
            f"输入共有 {len(input_rows)} 条，不能按每题 {args.completed_steps} 条分组"
        )

    question_count = len(input_rows) // args.completed_steps
    rows_by_question: list[list[dict[str, Any]]] = []
    selected_passages_by_question: list[list[dict[str, Any]]] = []
    remaining_passages_by_question: list[list[dict[str, Any]]] = []
    current_prompts: list[str] = []
    answers: list[str] = []

    for question_index in range(question_count):
        start = question_index * args.completed_steps
        state_rows = input_rows[start : start + args.completed_steps]
        question = state_rows[0]["question"]
        if any(row["question"] != question for row in state_rows):
            raise ValueError(f"第 {question_index} 组状态不属于同一个问题")
        if not state_rows[0]["answers"]:
            raise ValueError(f"第 {question_index} 组没有正确答案")

        # 每个后续状态的 passages 都由上一状态删除已选位置后原序保留得到。
        # 因此必须按“最大 Gain 的位置”恢复选择链，不能用标题或正文匹配：
        # 检索结果中确实可能出现内容完全相同但位置不同的重复文档。
        remaining_passages = list(state_rows[0]["passages"])
        selected_passages: list[dict[str, Any]] = []
        for state_index, state_row in enumerate(state_rows):
            passages = state_row["passages"]
            if not passages:
                raise ValueError(
                    f"第 {question_index} 组的第 {state_index + 1} 个状态没有候选文档"
                )
            if len(passages) != len(remaining_passages):
                raise ValueError(
                    f"第 {question_index} 组的第 {state_index + 1} 个状态"
                    "候选数量与上一状态删除结果不一致"
                )
            selected_index = max(
                range(len(passages)),
                key=lambda index: float(passages[index]["necessity_factors"]),
            )
            selected = passages[selected_index]
            selected_passages.append(selected)
            remaining_passages.pop(selected_index)

        # 已完成阶段中最后选中文档的 prompt_retrieved 就是当前完整证据集合 prompt。
        rows_by_question.append(state_rows)
        selected_passages_by_question.append(selected_passages)
        remaining_passages_by_question.append(remaining_passages)
        current_prompts.append(str(selected_passages[-1]["prompt_retrieved"]))
        answers.append(str(state_rows[0]["answers"][0]))

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()

    # 两阶段文件保存了 Gain，但没有保存绝对 loss。因此只补算每题当前 A+B 的
    # loss；空状态、单文档和所有 A+候选均不会重新计算。
    current_losses = compute_answer_nll(
        model,
        tokenizer,
        current_prompts,
        answers,
        args.lm_type,
        args.batch_size,
        f"恢复 Top-{args.completed_steps} 证据集合 loss",
        allow_nonfinite=True,
        error_log_path=str(error_log_path),
    )

    # 当前证据集合本身若在单样本重试后仍无有效 loss，就无法定义下一步 Gain。
    # 仅从最终输出中排除这些问题，其他问题继续计算。
    failed_questions = {
        index for index, loss in enumerate(current_losses) if not math.isfinite(loss)
    }

    for selection_step in range(
        args.completed_steps + 1,
        args.max_selected_documents + 1,
    ):
        candidate_prompts: list[str] = []
        candidate_answers: list[str] = []
        candidate_counts: list[int] = []

        for question_index in range(question_count):
            if question_index in failed_questions:
                candidate_counts.append(0)
                continue
            selected_passages = selected_passages_by_question[question_index]
            remaining_passages = remaining_passages_by_question[question_index]
            question = rows_by_question[question_index][0]["question"]
            candidate_counts.append(len(remaining_passages))
            for candidate in remaining_passages:
                candidate_prompts.append(
                    build_retrieval_prompt(
                        str(question),
                        [*selected_passages, candidate],
                        args.task,
                    )
                )
                candidate_answers.append(answers[question_index])

        candidate_losses = compute_answer_nll(
            model,
            tokenizer,
            candidate_prompts,
            candidate_answers,
            args.lm_type,
            args.batch_size,
            f"选择第 {selection_step} 篇文档",
            allow_nonfinite=True,
            error_log_path=str(error_log_path),
        )

        loss_cursor = 0
        next_prompts = list(current_prompts)
        next_losses = list(current_losses)
        for question_index in range(question_count):
            count = candidate_counts[question_index]
            if question_index in failed_questions:
                continue
            question_losses = candidate_losses[loss_cursor : loss_cursor + count]
            question_prompts = candidate_prompts[loss_cursor : loss_cursor + count]
            loss_cursor += count
            current_loss = current_losses[question_index]
            remaining_passages = remaining_passages_by_question[question_index]

            output_passages: list[dict[str, Any]] = []
            valid_candidate_indices: list[int] = []
            for candidate_index, (candidate, prompt, loss) in enumerate(
                zip(
                    remaining_passages,
                    question_prompts,
                    question_losses,
                    strict=True,
                )
            ):
                # 单样本重试后仍异常的候选没有可信监督值，只跳过这一篇；错误
                # 详情已经由 compute_answer_nll 写入 JSONL，不影响其他候选。
                if not math.isfinite(loss):
                    continue
                valid_candidate_indices.append(candidate_index)
                output_passages.append(
                    {
                        "title": candidate["title"],
                        "text": candidate["text"],
                        "has_answer": candidate["has_answer"],
                        "retrieval_score": candidate["retrieval_score"],
                        "prompt_retrieved": prompt,
                        "EM_with_retrieval": None,
                        "F1_with_retrieval": None,
                        "PPL_CD": None,
                        "necessity_factors": current_loss - loss,
                        "gradient_CD": None,
                        "grad_mass": None,
                    }
                )

            if not output_passages:
                failed_questions.add(question_index)
                error_record = {
                    "description": f"选择第 {selection_step} 篇文档",
                    "question_index": question_index,
                    "status": "dropped_question_no_finite_candidate",
                    "question": rows_by_question[question_index][0]["question"],
                }
                with error_log_path.open("a", encoding="utf-8") as error_file:
                    error_file.write(
                        json.dumps(error_record, ensure_ascii=False) + "\n"
                    )
                continue

            current_prompt = current_prompts[question_index]
            rows_by_question[question_index].append(
                {
                    "question": rows_by_question[question_index][0]["question"],
                    "answers": rows_by_question[question_index][0]["answers"],
                    "prompt_standard": current_prompt,
                    "passages": output_passages,
                }
            )

            # 为了得到严格的 Top-5，即使最大条件 Gain 为负也继续选择；所有分数
            # 仍完整保留，测试时可用最大 Gain<=0 实现动态 STOP。
            best_index = max(
                range(len(output_passages)),
                key=lambda index: output_passages[index]["necessity_factors"],
            )
            original_best_index = valid_candidate_indices[best_index]
            selected_passages_by_question[question_index].append(
                remaining_passages.pop(original_best_index)
            )
            next_prompts[question_index] = question_prompts[original_best_index]
            next_losses[question_index] = question_losses[original_best_index]

        if loss_cursor != len(candidate_losses):
            raise RuntimeError("候选 loss 与问题分组发生错位")
        current_prompts = next_prompts
        current_losses = next_losses

        # 每完成一层立即写出可恢复的标准数据。若后续阶段中断，可把该文件作为
        # 新 input_path，并把 completed_steps 改为当前 selection_step 后继续。
        flattened_output = [
            row
            for question_index, question_rows in enumerate(rows_by_question)
            if question_index not in failed_questions
            for row in question_rows
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(flattened_output, file, ensure_ascii=False, indent=2)
        print(
            f"已完成 Top-{selection_step}：{question_count} 个问题，"
            f"跳过 {len(failed_questions)} 个异常问题，"
            f"共保存 {len(flattened_output)} 条状态到 {output_path}"
        )


if __name__ == "__main__":
    main()
