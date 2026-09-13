#!/usr/bin/env python3
"""把多步条件 Gain 数据转换为现有 Selector 可直接读取的 JSONL 数据。"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence


# STOP 也作为一个普通“候选文档”交给现有 reranker。
# 推理时必须使用完全相同的字符串，才能让模型在文档与停止动作之间直接比较。
STOP_PASSAGE = "[STOP]\nThe current evidence is sufficient; do not add another document."


def iter_json_array(path: Path, chunk_size: int = 1024 * 1024) -> Iterator[dict[str, Any]]:
    """流式读取顶层 JSON 数组，避免把数 GB 的输入文件整体载入内存。"""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    array_started = False

    with path.open("r", encoding="utf-8") as file:
        while True:
            chunk = file.read(chunk_size)
            if chunk:
                buffer += chunk
            elif position >= len(buffer):
                break

            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1

                if not array_started:
                    if position >= len(buffer):
                        break
                    if buffer[position] != "[":
                        raise ValueError("输入文件的顶层结构必须是 JSON 数组。")
                    array_started = True
                    position += 1
                    continue

                while position < len(buffer) and (buffer[position].isspace() or buffer[position] == ","):
                    position += 1
                if position < len(buffer) and buffer[position] == "]":
                    return
                if position >= len(buffer):
                    break

                try:
                    item, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    if not chunk:
                        raise
                    break

                if not isinstance(item, dict):
                    raise ValueError("输入数组中的每个状态都必须是 JSON 对象。")
                yield item
                position = end

            # 已经成功解析的前缀不再保留，内存占用只与单个状态大小有关。
            if position:
                buffer = buffer[position:]
                position = 0

    if array_started:
        raise ValueError("输入 JSON 数组没有正常结束，文件可能尚未写完或已经损坏。")


def iter_trajectories(
    path: Path,
    expected_states_per_question: int,
) -> Iterator[list[dict[str, Any]]]:
    """把同一问题的连续状态组成一条轨迹，并严格检查轨迹是否完整。"""
    trajectory: list[dict[str, Any]] = []
    current_question: str | None = None

    for state in iter_json_array(path):
        question = state.get("question")
        if not isinstance(question, str) or not question:
            raise ValueError("发现缺少有效 question 的状态。")

        if current_question is None:
            current_question = question
        elif question != current_question:
            if len(trajectory) != expected_states_per_question:
                raise ValueError(
                    f"问题 {current_question!r} 只有 {len(trajectory)} 个状态，"
                    f"预期为 {expected_states_per_question} 个；输入文件可能不完整。"
                )
            yield trajectory
            trajectory = []
            current_question = question

        trajectory.append(state)

    if trajectory:
        if len(trajectory) != expected_states_per_question:
            raise ValueError(
                f"最后一个问题 {current_question!r} 只有 {len(trajectory)} 个状态，"
                f"预期为 {expected_states_per_question} 个；输入文件可能不完整。"
            )
        yield trajectory


def extract_gains(state: dict[str, Any], depth: int) -> list[float]:
    """读取并验证一个状态下所有候选文档的条件 Gain。"""
    passages = state.get("passages")
    if not isinstance(passages, list) or not passages:
        raise ValueError(f"问题 {state.get('question')!r} 的深度 {depth} 没有候选文档。")

    gains: list[float] = []
    for passage in passages:
        gain = passage.get("necessity_factors")
        if not isinstance(gain, (int, float)) or not math.isfinite(float(gain)):
            raise ValueError(
                f"问题 {state.get('question')!r} 的深度 {depth} 存在非法 Gain：{gain!r}"
            )
        gains.append(float(gain))
    return gains


def count_reachable_states(
    input_path: Path,
    expected_states_per_question: int,
    stop_threshold: float,
    max_depth: int,
) -> tuple[dict[int, int], dict[int, int], int]:
    """统计贪心策略可达状态：保留首个 STOP 状态，舍弃 STOP 之后的强制展开状态。"""
    reachable = defaultdict(int)
    stop_states = defaultdict(int)
    question_count = 0

    for trajectory in iter_trajectories(input_path, expected_states_per_question):
        question_count += 1
        for depth, state in enumerate(trajectory[: max_depth + 1]):
            gains = extract_gains(state, depth)
            reachable[depth] += 1
            if max(gains) <= stop_threshold:
                stop_states[depth] += 1
                break

    return dict(reachable), dict(stop_states), question_count


def parse_depth_ratios(value: str, depth_count: int) -> list[float] | None:
    """解析各深度配比；natural 表示完整保留真实贪心轨迹分布。"""
    if value.lower() == "natural":
        return None

    ratios = [float(part.strip()) for part in value.split(",")]
    if len(ratios) != depth_count:
        raise ValueError(f"--depth-ratios 必须提供 {depth_count} 个数。")
    if any(ratio <= 0.0 for ratio in ratios):
        raise ValueError("所有深度配比都必须大于 0。")
    total = sum(ratios)
    return [ratio / total for ratio in ratios]


def calculate_depth_targets(
    available: dict[int, int],
    ratios: list[float] | None,
    max_total_states: int | None,
) -> dict[int, int]:
    """根据目标配比计算各深度保留量；只下采样，绝不复制少量深层样本。"""
    if ratios is None and max_total_states is None:
        return dict(available)

    depth_count = len(available)
    if ratios is None:
        available_total = sum(available.values())
        ratios = [available[depth] / available_total for depth in range(depth_count)]

    # 用户指定配比时，总量还要受到最稀缺深度的约束，确保绝不复制样本。
    ratio_capacity = math.floor(
        min(available.get(depth, 0) / ratio for depth, ratio in enumerate(ratios))
    )
    total_target = min(sum(available.values()), ratio_capacity)
    if max_total_states is not None:
        total_target = min(total_target, max_total_states)

    # 先向下取整，再按小数余量补足，保证最终条数恰好等于 total_target。
    exact_targets = [total_target * ratio for ratio in ratios]
    targets = {
        depth: min(available.get(depth, 0), math.floor(exact_targets[depth]))
        for depth in range(depth_count)
    }
    remaining = total_target - sum(targets.values())
    remainder_order = sorted(
        range(depth_count),
        key=lambda depth: exact_targets[depth] - math.floor(exact_targets[depth]),
        reverse=True,
    )
    for depth in remainder_order:
        if remaining == 0:
            break
        if targets[depth] < available.get(depth, 0):
            targets[depth] += 1
            remaining -= 1

    if remaining != 0:
        raise RuntimeError(f"无法在不复制样本的条件下分配剩余 {remaining} 条数据。")
    if any(target == 0 for target in targets.values()):
        raise ValueError("指定配比导致某个深度没有样本，请调整配比或 max-depth。")
    return targets


def should_keep(seen: int, available: int, target: int) -> bool:
    """在单次顺序扫描中均匀下采样，并保证最终恰好保留 target 条。"""
    if target >= available:
        return True
    return ((seen + 1) * target) // available > (seen * target) // available


def transform_gain(gain: float, stop_threshold: float, temperature: float) -> float:
    """把 Gain 映射到 (0, 2)，同时让 STOP 的分数 1.0 精确对应停止阈值。"""
    return 1.0 + math.tanh((gain - stop_threshold) / temperature)


def passage_text(passage: dict[str, Any]) -> str:
    """严格沿用旧 data2selector.py 的 title + 换行 + text 表示。"""
    title = passage.get("title")
    text = passage.get("text")
    if not isinstance(title, str) or not isinstance(text, str):
        raise ValueError("候选文档必须同时包含字符串 title 和 text。")
    return f"{title}\n{text}"


def convert_state(
    state: dict[str, Any],
    depth: int,
    stop_threshold: float,
    score_temperature: float,
) -> dict[str, Any]:
    """将一个决策状态转换成旧训练器要求的 query/pos/neg/score 格式。"""
    passages = state["passages"]
    gains = extract_gains(state, depth)
    candidates = [
        (passage_text(passage), transform_gain(gain, stop_threshold, score_temperature))
        for passage, gain in zip(passages, gains, strict=True)
    ]

    # STOP 的原始条件 Gain 定义为阈值，因此变换后的 teacher score 恒为 1.0。
    # 若最佳文档 Gain 不超过阈值，STOP 会自然排在第一位成为正样本。
    candidates.append((STOP_PASSAGE, 1.0))
    candidates.sort(key=lambda pair: pair[1], reverse=True)

    prompt_standard = state.get("prompt_standard")
    if not isinstance(prompt_standard, str) or not prompt_standard:
        raise ValueError(
            f"问题 {state.get('question')!r} 的深度 {depth} 缺少 prompt_standard。"
        )

    return {
        # prompt_standard 已由原监督脚本按同一模板生成：
        # 深度 0 是原始问题，后续深度则包含当前已选证据；候选文档仍单独作为 passage。
        "query": prompt_standard,
        "pos": [candidates[0][0]],
        "neg": [candidate[0] for candidate in candidates[1:]],
        "pos_scores": [candidates[0][1]],
        "neg_scores": [candidate[1] for candidate in candidates[1:]],
        "prompt": (
            "Given a query A and a passage B, determine whether the passage directly or indirectly "
            "contains an answer to the query by providing a prediction of either 'Yes' or 'No'."
        ),
    }


def write_dataset(
    input_path: Path,
    output_path: Path,
    expected_states_per_question: int,
    stop_threshold: float,
    score_temperature: float,
    max_depth: int,
    available: dict[int, int],
    targets: dict[int, int],
) -> dict[int, int]:
    """按目标深度配比写出 JSONL；同一轨迹遇到首个 STOP 后立即结束。"""
    seen = defaultdict(int)
    written = defaultdict(int)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for trajectory in iter_trajectories(input_path, expected_states_per_question):
            for depth, state in enumerate(trajectory[: max_depth + 1]):
                gains = extract_gains(state, depth)
                depth_seen = seen[depth]
                if should_keep(depth_seen, available[depth], targets[depth]):
                    record = convert_state(state, depth, stop_threshold, score_temperature)
                    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written[depth] += 1
                seen[depth] += 1

                if max(gains) <= stop_threshold:
                    break

    if dict(written) != targets:
        raise RuntimeError(f"实际写出量 {dict(written)} 与目标量 {targets} 不一致。")
    return dict(written)


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数。"""
    parser = argparse.ArgumentParser(
        description="将 Top-5 条件 Gain 数据转换为支持显式 STOP 的 Selector 训练数据。"
    )
    parser.add_argument("--input", type=Path, required=True, help="Top-5 条件监督 JSON 文件。")
    parser.add_argument("--output", type=Path, required=True, help="输出 JSONL 文件。")
    parser.add_argument(
        "--stop-threshold",
        type=float,
        default=0.01,
        help="最大条件 Gain 不超过该值时选择 STOP；默认 0.01，用于排除近零数值噪声。",
    )
    parser.add_argument(
        "--score-temperature",
        type=float,
        default=1.0,
        help="tanh 分数变换温度，必须大于 0；越小越强调文档间差异。",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=4,
        help="最多使用到第几个状态，0 表示从空集合选择第一篇，4 表示最多选择五篇。",
    )
    parser.add_argument(
        "--expected-states-per-question",
        type=int,
        default=5,
        help="每个问题在输入中应有的状态数，用于发现未完成文件。",
    )
    parser.add_argument(
        "--depth-ratios",
        default="natural",
        help=(
            "各状态深度目标配比，例如 0.4,0.35,0.15,0.07,0.03；"
            "默认 natural，完整保留首个 STOP 之前的真实轨迹分布。"
        ),
    )
    parser.add_argument(
        "--max-total-states",
        type=int,
        default=None,
        help="最多写出的训练状态总数；默认不限制，例如 10000 表示按深度配比生成一万条。",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="只打印可达状态、STOP 和目标配比，不写训练文件。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """先验证并统计完整输入，再按贪心可达轨迹生成训练数据。"""
    args = build_parser().parse_args(argv)
    if args.score_temperature <= 0.0:
        raise ValueError("--score-temperature 必须大于 0。")
    if args.max_depth < 0 or args.max_depth >= args.expected_states_per_question:
        raise ValueError("--max-depth 必须位于 0 到 expected-states-per-question-1 之间。")
    if args.max_total_states is not None and args.max_total_states <= 0:
        raise ValueError("--max-total-states 必须大于 0。")

    depth_count = args.max_depth + 1
    ratios = parse_depth_ratios(args.depth_ratios, depth_count)
    reachable, stop_states, question_count = count_reachable_states(
        args.input,
        args.expected_states_per_question,
        args.stop_threshold,
        args.max_depth,
    )
    targets = calculate_depth_targets(reachable, ratios, args.max_total_states)

    report: dict[str, Any] = {
        "questions": question_count,
        "stop_threshold": args.stop_threshold,
        "score_temperature": args.score_temperature,
        "reachable_states_by_depth": reachable,
        "stop_states_by_depth": stop_states,
        "target_states_by_depth": targets,
        "total_target_states": sum(targets.values()),
        "depth_ratios": "natural" if ratios is None else ratios,
    }

    if not args.analyze_only:
        report["written_states_by_depth"] = write_dataset(
            args.input,
            args.output,
            args.expected_states_per_question,
            args.stop_threshold,
            args.score_temperature,
            args.max_depth,
            reachable,
            targets,
        )
        report["output"] = str(args.output)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
