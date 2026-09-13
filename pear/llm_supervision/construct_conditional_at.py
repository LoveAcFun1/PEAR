"""从 ``data_middle.json`` 构造两步贪心文档选择监督数据。

本脚本完整模拟如下贪心过程，而不是从数据中读取一个预先给定的 A：

1. 当前证据为空，计算每篇检索候选文档的单文档 Gain，并选择最优文档 A；
2. 固定第一步真正选出的 A，计算每篇剩余候选的条件 Gain，并选择最优文档 B；
3. 同时记录第二步是否应当停止：若所有条件 Gain 都不大于 0，则继续加入文档
   已不能降低正确答案的 NLL。

Gain 的定义与原项目 ``construct_at.py`` 完全一致，均使用正确答案的逐 token
平均负对数似然（NLL）：

    Gain(c | C) = NLL(answer | question, C)
                  - NLL(answer | question, C + c)

Gain 为正表示新文档让正确答案更容易生成；Gain 为负表示新文档产生了干扰。
脚本仅新增一个独立文件，不修改原项目任何代码。
"""

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# 允许直接执行本文件，同时复用 GainRAG/gainRAG 下的已有项目模块。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_inference.build_prompts import llm_prompts
from rag_workflow.prompts import INSTRUCTION_PROMPT, TASK_INST


def tokens_tokenize(
    prompts: list[str], answers: list[str], tokenizer: AutoTokenizer
) -> tuple[list[dict[str, list[int]]], list[list[int]]]:
    """Tokenize prompts and append answer tokens for teacher-forced NLL."""
    prompt_ids = [
        tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts
    ]
    answer_ids = [
        tokenizer(answer, add_special_tokens=False)["input_ids"] for answer in answers
    ]
    inputs = [
        {"prompt_token_ids": prompt + answer}
        for prompt, answer in zip(prompt_ids, answer_ids, strict=True)
    ]
    return inputs, answer_ids


def pad_and_tokenizer(
    inputs: list[dict[str, list[int]]],
    answer_ids: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Pad tokenized sequences and mask labels outside answer spans."""
    max_length = max(len(item["prompt_token_ids"]) for item in inputs)
    padded_inputs: list[list[int]] = []
    labels: list[list[int]] = []
    prompt_lengths: list[int] = []
    for item, answer in zip(inputs, answer_ids, strict=True):
        token_ids = item["prompt_token_ids"]
        answer_length = len(answer)
        prompt_lengths.append(len(token_ids) - answer_length)
        padding_length = max_length - len(token_ids)
        padded_inputs.append(token_ids + [pad_id] * padding_length)
        label = [-100] * len(token_ids)
        label[-answer_length:] = answer
        labels.append(label + [-100] * padding_length)
    return (
        torch.tensor(padded_inputs, device=device),
        torch.tensor(labels, device=device),
        prompt_lengths,
    )


def get_safe_batch_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """计算与原 ``get_batch_loss`` 等价、但兼容当前多卡环境的答案 loss。

    原函数一次性把包含 ``-100`` 的 padding 标签传给 CUDA CrossEntropyLoss。
    当前服务器的 PyTorch/CUDA 组合在多样本、不同长度 padding 时偶尔没有正确
    忽略这些位置，从而触发 device-side assert。这里先逐样本取出非 ``-100``
    的有效答案位置，再计算完全相同的平均交叉熵；数学定义没有任何变化。
    """

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    sample_losses: list[torch.Tensor] = []
    vocabulary_size = shift_logits.size(-1)

    for sample_logits, sample_labels in zip(shift_logits, shift_labels, strict=True):
        valid_mask = sample_labels != -100
        valid_labels = sample_labels[valid_mask]
        if valid_labels.numel() == 0:
            raise ValueError("某条样本没有可用于监督的答案 token")
        if valid_labels.min() < 0 or valid_labels.max() >= vocabulary_size:
            raise ValueError(
                "答案 token 超出模型输出词表范围："
                f"min={int(valid_labels.min())}, max={int(valid_labels.max())}, "
                f"vocab_size={vocabulary_size}"
            )

        # reduction="mean" 对该样本全部答案 token 求平均，与原实现一致。
        sample_losses.append(
            torch.nn.functional.cross_entropy(
                sample_logits[valid_mask].float(),
                valid_labels,
                reduction="mean",
            )
        )

    return torch.stack(sample_losses)


def parse_args() -> argparse.Namespace:
    """解析命令行参数，并给出适合小规模预实验的默认配置。"""

    parser = argparse.ArgumentParser(
        description="从空证据开始，构造空→A→A+B 的两步贪心监督数据。"
    )
    parser.add_argument(
        "--data_path",
        required=True,
        help="尚未计算 necessity_factors 的 data_middle.json 路径。",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        help="保存两步贪心监督数据的 JSON 路径。",
    )
    parser.add_argument(
        "--model_path",
        required=True,
        help="Local teacher model path or Hugging Face model identifier.",
    )
    parser.add_argument("--lm_type", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--task", default="HotpotQA")
    parser.add_argument(
        "--sample_size",
        type=int,
        default=-1,
        help="处理的问题数；默认 -1，表示按原顺序使用全部问题。",
    )
    parser.add_argument(
        "--candidate_pool_size",
        type=int,
        default=-1,
        help="每题使用的候选文档数；默认 -1，表示使用全部检索文档。",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="计算正确答案 NLL 时的前向 batch 大小。",
    )
    parser.add_argument("--seed", type=int, default=2024)
    return parser.parse_args()


def build_retrieval_prompt(
    question: str,
    passages: list[dict[str, Any]],
    task: str,
) -> str:
    """严格沿用项目模板，将一篇或多篇证据拼成检索增强 prompt。

    原项目的证据格式为 ``Passage #k  title:`` 和 ``Passage #k  text:``。
    这里仅把同一格式自然扩展到 Passage #2；任务指令和 Input 部分仍直接调用
    ``INSTRUCTION_PROMPT`` 与 ``TASK_INST``，不额外增加任何提示词。
    """

    evidence_parts: list[str] = []
    for passage_number, passage in enumerate(passages, start=1):
        evidence_parts.append(
            f"Passage #{passage_number}  title:{passage.get('title', '')}\n"
            f"Passage #{passage_number}  text:{passage.get('text', '')}"
        )

    # 末尾两个换行与 construct_at.py 构造单文档 evidence 的方式一致。
    evidence = "\n\n".join(evidence_parts) + "\n\n"
    return INSTRUCTION_PROMPT["Instruction_With_Retrieval"].format_map(
        {
            "passage": evidence,
            "instruction": TASK_INST[task],
            "input": question,
        }
    )


def compute_answer_nll(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    answers: list[str],
    lm_type: str,
    batch_size: int,
    description: str,
    *,
    allow_nonfinite: bool = False,
    error_log_path: str | None = None,
) -> list[float]:
    """复用 ``construct_at.py`` 的 teacher-forcing 逻辑计算答案 NLL。

    只监督答案 token，prompt token 的 label 全部设为 -100。返回值是每条样本
    在正确答案 token 上的平均交叉熵，因此数值越小表示模型越容易给出正确答案。
    """

    if len(prompts) != len(answers):
        raise ValueError("prompts 与 answers 的数量不一致")
    if not prompts:
        return []

    # 必须调用项目已有 llm_prompts，确保 Qwen chat template 与原流程完全一致。
    chat_prompts = llm_prompts(lm_type, prompts, tokenizer, tokenize=False)
    input_ids_list, answer_ids_list = tokens_tokenize(
        chat_prompts,
        answers,
        tokenizer,
    )

    all_losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for start in tqdm(
            range(0, len(input_ids_list), batch_size),
            desc=description,
        ):
            end = min(start + batch_size, len(input_ids_list))
            input_ids, labels, _ = pad_and_tokenizer(
                input_ids_list[start:end],
                answer_ids_list[start:end],
                model.config.eos_token_id,
                model.device,
            )
            # pad_and_tokenizer 只返回补齐后的 token，没有返回 attention_mask。
            # 多样本 batch 的序列长度不同时，Qwen 的 SDPA 若看见右侧补齐位置，
            # 可能在这些无效 query 上产生 NaN，并进一步污染整个 batch 的 loss。
            # 因此按补齐前的真实长度显式构造 mask；真实 eos token 不会被误屏蔽。
            batch_sequence_lengths = torch.tensor(
                [len(item["prompt_token_ids"]) for item in input_ids_list[start:end]],
                device=input_ids.device,
            )
            token_positions = torch.arange(
                input_ids.size(1),
                device=input_ids.device,
            ).unsqueeze(0)
            attention_mask = token_positions < batch_sequence_lengths.unsqueeze(1)

            # 显式执行“模型主体 → 对齐设备 → lm_head”三个步骤，与
            # Qwen2ForCausalLM.forward 的数学计算完全相同。当前默认单卡运行时
            # 两者位于同一设备；保留显式对齐可防止以后改回多卡时静默得到错误值。
            hidden_states = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            lm_head_device = model.get_output_embeddings().weight.device
            hidden_states = hidden_states.to(lm_head_device)
            logits = model.get_output_embeddings()(hidden_states)

            # labels 也移到 logits 所在设备。安全版本仍计算原有的逐答案 token
            # 平均交叉熵，只是不再把 padding 的 -100 行交给 CUDA loss kernel。
            labels = labels.to(logits.device)
            batch_losses = get_safe_batch_loss(logits, labels)
            batch_loss_values = [float(loss) for loss in batch_losses.detach().cpu()]

            # 在异常单条重试前先释放原 batch 的隐藏状态和大词表 logits，避免
            # “原 batch + 重试样本”同时驻留显存导致 OOM。
            del (
                input_ids,
                labels,
                attention_mask,
                batch_sequence_lengths,
                token_positions,
                hidden_states,
                logits,
                batch_losses,
            )
            if not all(math.isfinite(value) for value in batch_loss_values):
                if not allow_nonfinite:
                    raise FloatingPointError(
                        f"{description} 在样本区间 [{start}, {end}) 产生非有限 loss"
                    )

                # 多样本 batch 可能因极端长度组合产生非有限值。仅对异常位置
                # 使用 batch_size=1 重算，正常位置直接复用，避免丢弃整个 batch。
                for offset, loss_value in enumerate(batch_loss_values):
                    if math.isfinite(loss_value):
                        continue
                    sample_index = start + offset
                    retry_input_ids, retry_labels, _ = pad_and_tokenizer(
                        [input_ids_list[sample_index]],
                        [answer_ids_list[sample_index]],
                        model.config.eos_token_id,
                        model.device,
                    )
                    retry_attention_mask = torch.ones_like(
                        retry_input_ids,
                        dtype=torch.bool,
                    )
                    retry_hidden_states = model.model(
                        input_ids=retry_input_ids,
                        attention_mask=retry_attention_mask,
                        use_cache=False,
                        return_dict=True,
                    ).last_hidden_state
                    retry_hidden_states = retry_hidden_states.to(lm_head_device)
                    retry_logits = model.get_output_embeddings()(retry_hidden_states)
                    retry_labels = retry_labels.to(retry_logits.device)
                    retry_loss = float(
                        get_safe_batch_loss(retry_logits, retry_labels)[0]
                        .detach()
                        .cpu()
                    )
                    batch_loss_values[offset] = retry_loss

                    status = (
                        "recovered_single_sample"
                        if math.isfinite(retry_loss)
                        else "skipped_nonfinite"
                    )
                    error_record = {
                        "description": description,
                        "flat_sample_index": sample_index,
                        "status": status,
                        "batch_loss": loss_value if math.isfinite(loss_value) else None,
                        "retry_loss": retry_loss if math.isfinite(retry_loss) else None,
                        "answer": answers[sample_index],
                        "prompt": prompts[sample_index],
                    }
                    message = json.dumps(error_record, ensure_ascii=False)
                    print(f"\n[非有限 loss] {message}", file=sys.stderr)
                    if error_log_path is not None:
                        with Path(error_log_path).open(
                            "a",
                            encoding="utf-8",
                        ) as error_file:
                            error_file.write(message + "\n")

                    del (
                        retry_input_ids,
                        retry_labels,
                        retry_attention_mask,
                        retry_hidden_states,
                        retry_logits,
                    )

            all_losses.extend(batch_loss_values)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_losses


def validate_item(item: dict[str, Any], dataset_index: int) -> None:
    """在加载模型前检查输入字段，避免昂贵推理中途才因坏数据失败。"""

    required_fields = ("question", "answers", "prompt_standard", "passages")
    for field in required_fields:
        if field not in item:
            raise KeyError(f"第 {dataset_index} 条数据缺少字段：{field}")
    if not item["answers"]:
        raise ValueError(f"第 {dataset_index} 条数据没有正确答案")
    if len(item["passages"]) < 2:
        raise ValueError(f"第 {dataset_index} 条数据不足两篇候选文档")
    for passage_index, passage in enumerate(item["passages"]):
        if "title" not in passage or "text" not in passage:
            raise KeyError(
                f"第 {dataset_index} 条数据的第 {passage_index} 篇文档"
                "缺少 title 或 text"
            )


def main() -> None:
    """执行空证据选 A、固定 A 再选 B 的完整两步贪心流程。"""

    args = parse_args()
    if args.sample_size == 0 or args.sample_size < -1:
        raise ValueError("sample_size 必须为正整数或 -1")
    if args.candidate_pool_size != -1 and args.candidate_pool_size < 2:
        raise ValueError("candidate_pool_size 必须至少为 2，或设为 -1 使用全部文档")
    if args.batch_size < 1:
        raise ValueError("batch_size 至少为 1")

    set_seed(args.seed)
    rng = random.Random(args.seed)
    data_path = Path(args.data_path)
    output_path = Path(args.output_path)
    model_path = Path(args.model_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"输入数据不存在：{data_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"模型目录不存在：{model_path}")

    with data_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("输入数据必须是非空 JSON 列表")
    if args.sample_size > len(data):
        raise ValueError(f"sample_size={args.sample_size} 超过总数据量 {len(data)}")

    # 默认不采样问题，严格按照 data_middle.json 的原始顺序处理全部数据。
    # 只有显式传入正整数 sample_size 时，才启用可复现的小规模调试采样。
    if args.sample_size == -1:
        sampled_indices = list(range(len(data)))
    else:
        sampled_indices = sorted(rng.sample(range(len(data)), args.sample_size))

    prepared_items: list[dict[str, Any]] = []
    empty_prompts: list[str] = []
    empty_answers: list[str] = []
    singleton_prompts: list[str] = []
    singleton_answers: list[str] = []

    for dataset_index in sampled_indices:
        item = data[dataset_index]
        validate_item(item, dataset_index)
        passages = item["passages"]
        if args.candidate_pool_size > len(passages):
            raise ValueError(
                f"candidate_pool_size={args.candidate_pool_size} 超过第 "
                f"{dataset_index} 条数据的文档数 {len(passages)}"
            )

        # 默认完整保留 data_middle 中的全部检索文档，不进行候选采样，也不根据
        # data_train 的历史分数预选文档。只有显式指定正整数候选数时，才为冒烟
        # 测试启用随机子集；正式默认流程会现场比较全部 25 篇并真正选出 A。
        if args.candidate_pool_size == -1:
            candidate_indices = list(range(len(passages)))
        else:
            candidate_indices = sorted(
                rng.sample(range(len(passages)), args.candidate_pool_size)
            )
        gold_answer = str(item["answers"][0])

        # 空证据 prompt 直接读取 data_middle 已保存的 prompt_standard，避免重新
        # 拼接时引入任何空格或换行差异。
        empty_prompts.append(str(item["prompt_standard"]))
        empty_answers.append(gold_answer)

        candidate_records: list[dict[str, Any]] = []
        for source_index in candidate_indices:
            passage = passages[source_index]

            # 单文档 prompt 同样优先读取 data_middle 的现成字段；这就是原项目
            # construct_at.py 用于“空状态选择 A”的完全相同输入。
            if "prompt_retrieved" in passage:
                singleton_prompt = str(passage["prompt_retrieved"])
            else:
                singleton_prompt = build_retrieval_prompt(
                    str(item["question"]),
                    [passage],
                    args.task,
                )
            singleton_prompts.append(singleton_prompt)
            singleton_answers.append(gold_answer)
            candidate_records.append(
                {
                    "source_passage_index": source_index,
                    "title": passage.get("title", ""),
                    "text": passage.get("text", ""),
                    "retrieval_score": passage.get("retrieval_score"),
                    "has_answer": passage.get("has_answer"),
                    "EM_with_retrieval": passage.get("EM_with_retrieval"),
                    "F1_with_retrieval": passage.get("F1_with_retrieval"),
                    "prompt_singleton": singleton_prompt,
                }
            )

        prepared_items.append(
            {
                "dataset_index": dataset_index,
                "question": item["question"],
                "answers": item["answers"],
                "gold_answer_used_for_loss": gold_answer,
                "prompt_empty": item["prompt_standard"],
                "candidate_pool": candidate_records,
            }
        )

    # 原仓库 load_model 中配置的是旧模型目录，所以这里使用服务器实际模型路径。
    # 服务器每张 RTX 5880 有约 48 GB 空闲显存，Qwen2.5-7B 的 BF16 权重可完整
    # 放入一张卡。固定 cuda:0 可以避免 device_map="auto" 把模型拆到 8 张卡后，
    # Accelerate 在跨卡 lm_head 和多样本 batch 上产生全零 logits 或 NaN。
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

    # 第一阶段：分别计算“什么都不给”和“只给一篇候选文档”的正确答案 NLL。
    empty_losses = compute_answer_nll(
        model,
        tokenizer,
        empty_prompts,
        empty_answers,
        args.lm_type,
        args.batch_size,
        "计算空证据答案 NLL",
    )
    singleton_losses = compute_answer_nll(
        model,
        tokenizer,
        singleton_prompts,
        singleton_answers,
        args.lm_type,
        args.batch_size,
        "第一步：计算单文档答案 NLL",
    )

    # 根据第一阶段的实际 Gain 选择 A。随后只构造以该 A 开头的 A+B、A+C……，
    # 不计算 B+A，更不枚举候选文档之间的所有排列，严格符合贪心算法。
    singleton_cursor = 0
    pair_prompts: list[str] = []
    pair_answers: list[str] = []
    for item_position, prepared in enumerate(prepared_items):
        candidate_pool = prepared["candidate_pool"]
        empty_loss = empty_losses[item_position]
        for candidate in candidate_pool:
            singleton_loss = singleton_losses[singleton_cursor]
            singleton_cursor += 1
            candidate["answer_nll_singleton"] = singleton_loss
            candidate["singleton_gain"] = empty_loss - singleton_loss

        ranked_first_step = sorted(
            candidate_pool,
            key=lambda candidate: candidate["singleton_gain"],
            reverse=True,
        )
        for rank, candidate in enumerate(ranked_first_step, start=1):
            candidate["singleton_gain_rank"] = rank

        selected_a = ranked_first_step[0]
        prepared["answer_nll_empty"] = empty_loss
        prepared["selected_A"] = {
            key: value for key, value in selected_a.items() if key != "prompt_singleton"
        }
        prepared["prompt_A"] = selected_a["prompt_singleton"]
        prepared["answer_nll_A"] = selected_a["answer_nll_singleton"]

        source_item = data[prepared["dataset_index"]]
        passage_a = source_item["passages"][selected_a["source_passage_index"]]
        second_step_candidates: list[dict[str, Any]] = []
        for candidate in candidate_pool:
            if candidate["source_passage_index"] == selected_a["source_passage_index"]:
                continue
            passage_b = source_item["passages"][candidate["source_passage_index"]]
            pair_prompt = build_retrieval_prompt(
                str(prepared["question"]),
                [passage_a, passage_b],
                args.task,
            )
            pair_prompts.append(pair_prompt)
            pair_answers.append(prepared["gold_answer_used_for_loss"])
            second_step_candidates.append(
                {
                    "source_passage_index": candidate["source_passage_index"],
                    "title": candidate["title"],
                    "text": candidate["text"],
                    "retrieval_score": candidate["retrieval_score"],
                    "has_answer": candidate["has_answer"],
                    "EM_with_retrieval": candidate["EM_with_retrieval"],
                    "F1_with_retrieval": candidate["F1_with_retrieval"],
                    "singleton_gain": candidate["singleton_gain"],
                    "prompt_A_plus_candidate": pair_prompt,
                }
            )
        prepared["second_step_candidates"] = second_step_candidates

    # 第二阶段：A 已固定，只比较 A+B、A+C……对应的正确答案 NLL。
    pair_losses = compute_answer_nll(
        model,
        tokenizer,
        pair_prompts,
        pair_answers,
        args.lm_type,
        args.batch_size,
        "第二步：计算 A+候选答案 NLL",
    )

    pair_cursor = 0
    for prepared in prepared_items:
        loss_a = prepared["answer_nll_A"]
        second_step_candidates = prepared["second_step_candidates"]
        for candidate in second_step_candidates:
            pair_loss = pair_losses[pair_cursor]
            pair_cursor += 1
            candidate["answer_nll_A_plus_candidate"] = pair_loss
            candidate["conditional_gain_given_A"] = loss_a - pair_loss

        ranked_second_step = sorted(
            second_step_candidates,
            key=lambda candidate: candidate["conditional_gain_given_A"],
            reverse=True,
        )
        for rank, candidate in enumerate(ranked_second_step, start=1):
            candidate["conditional_gain_rank"] = rank

        selected_b = ranked_second_step[0]
        prepared["selected_B"] = {
            key: value
            for key, value in selected_b.items()
            if key != "prompt_A_plus_candidate"
        }
        # STOP 的价值按 0 定义：什么也不加，答案 NLL 不发生变化。因此最佳条件
        # Gain<=0 时应停止；仍保留 selected_B，便于分析“若强制选 B 会选谁”。
        prepared["stop_gain"] = 0.0
        prepared["should_stop_after_A"] = selected_b["conditional_gain_given_A"] <= 0.0
        prepared["greedy_action_after_A"] = (
            "STOP" if prepared["should_stop_after_A"] else "ADD_SELECTED_B"
        )

        # 两个训练状态使用完全相同的任务提示；区别只来自当前证据集合。这里保存
        # 结构化监督，后续可直接转换为回归、排序或偏好训练数据。
        prepared["training_states"] = [
            {
                "state": "EMPTY",
                "current_evidence_indices": [],
                "candidate_targets": [
                    {
                        "source_passage_index": candidate["source_passage_index"],
                        "gain": candidate["singleton_gain"],
                    }
                    for candidate in prepared["candidate_pool"]
                ],
                "best_action": prepared["selected_A"]["source_passage_index"],
            },
            {
                "state": "AFTER_A",
                "current_evidence_indices": [
                    prepared["selected_A"]["source_passage_index"]
                ],
                "candidate_targets": [
                    {
                        "source_passage_index": candidate["source_passage_index"],
                        "gain": candidate["conditional_gain_given_A"],
                    }
                    for candidate in second_step_candidates
                ],
                "stop_gain": 0.0,
                "best_action": prepared["greedy_action_after_A"],
            },
        ]

    if singleton_cursor != len(singleton_losses) or pair_cursor != len(pair_losses):
        raise RuntimeError("loss 数量与候选文档数量不一致，拒绝写出错位标签")

    # 严格转换成 data_train.json 的组织形式：最外层直接是样本列表，每条样本
    # 只有 question、answers、prompt_standard、passages 四个字段；每篇 passage
    # 也使用原来的字段名，并把当前状态下的 Gain 写入 necessity_factors。
    output: list[dict[str, Any]] = []
    for prepared in prepared_items:
        empty_state_passages: list[dict[str, Any]] = []
        for candidate in prepared["candidate_pool"]:
            empty_state_passages.append(
                {
                    "title": candidate["title"],
                    "text": candidate["text"],
                    "has_answer": candidate["has_answer"],
                    "retrieval_score": candidate["retrieval_score"],
                    "prompt_retrieved": candidate["prompt_singleton"],
                    "EM_with_retrieval": candidate["EM_with_retrieval"],
                    "F1_with_retrieval": candidate["F1_with_retrieval"],
                    # 本方法只计算 loss Gain，没有计算 construct_at.py 的梯度
                    # 归因量。为保持字段结构一致而不伪造数值，这三个字段置空。
                    "PPL_CD": None,
                    "necessity_factors": candidate["singleton_gain"],
                    "gradient_CD": None,
                    "grad_mass": None,
                }
            )
        output.append(
            {
                "question": prepared["question"],
                "answers": prepared["answers"],
                "prompt_standard": prepared["prompt_empty"],
                "passages": empty_state_passages,
            }
        )

        # 第二条样本仍使用完全相同的四字段格式。此时 prompt_standard 表示当前
        # 已有证据 A；每个 prompt_retrieved 则表示 A+候选，necessity_factors
        # 是 loss(A)-loss(A+候选)。A 本身不再作为第二步候选出现。
        after_a_passages: list[dict[str, Any]] = []
        for candidate in prepared["second_step_candidates"]:
            after_a_passages.append(
                {
                    "title": candidate["title"],
                    "text": candidate["text"],
                    "has_answer": candidate["has_answer"],
                    "retrieval_score": candidate["retrieval_score"],
                    "prompt_retrieved": candidate["prompt_A_plus_candidate"],
                    # 原 EM/F1 是单文档生成指标，不能冒充 A+候选的生成指标。
                    # 保留相同字段但置空，避免产生错误监督。
                    "EM_with_retrieval": None,
                    "F1_with_retrieval": None,
                    "PPL_CD": None,
                    "necessity_factors": candidate["conditional_gain_given_A"],
                    "gradient_CD": None,
                    "grad_mass": None,
                }
            )
        output.append(
            {
                "question": prepared["question"],
                "answers": prepared["answers"],
                "prompt_standard": prepared["prompt_A"],
                "passages": after_a_passages,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    stop_count = sum(item["should_stop_after_A"] for item in prepared_items)
    print(f"完成：{len(prepared_items)} 个原问题，共输出 {len(output)} 条标准训练样本")
    print(f"第一步候选数：{len(singleton_losses)}")
    print(f"第二步 A+候选组合数：{len(pair_losses)}")
    print(f"第一步后选择 STOP 的问题数：{stop_count}")
    print(f"结果已保存到：{output_path}")


if __name__ == "__main__":
    main()
