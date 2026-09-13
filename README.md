# PEAR: Progressive Evidence Acquisition via Marginal Utility Distillation

PEAR is a state-conditioned evidence selector for retrieval-augmented generation. Instead of assigning each document a fixed relevance score, PEAR estimates the document's **marginal information value (MIV)** under the evidence already selected:

\[
U(c_i \mid C_t)=\operatorname{NLL}(y\mid q,C_t)-\operatorname{NLL}(y\mid q,C_t\oplus c_i).
\]

At every step, the selector ranks the remaining documents together with a special `STOP` candidate. The first step is forced to select a document. From the second step onward, retrieval terminates when `STOP` receives the highest score, or after five documents have been selected.

## Repository scope

This repository contains the code required to reproduce the PEAR pipeline:

1. compute teacher MIV with an answer-aware language model;
2. build teacher-greedy and counterfactual evidence states;
3. remove answer-damaging transitions and balance evidence depths;
4. distill 24 document candidates plus `STOP` into a GTE reranker with KL divergence;
5. perform fixed-depth or progressive evidence selection;
6. generate answers and report EM/F1.

Models, datasets, retrieval indexes, generated outputs, and checkpoints are intentionally not included.

## Method at a glance

- **Teacher:** Qwen2.5-7B-Instruct in the reported experiments.
- **Student:** `Alibaba-NLP/gte-multilingual-reranker-base`.
- **Training group:** 24 documents + one `STOP` candidate.
- **Teacher score:** `asinh((MIV - 0.01) / 0.5)` for documents; `0.0` for `STOP`.
- **Objective:** group-wise KL divergence between teacher and student distributions.
- **Context lengths:** 1,024 query/evidence-state tokens + 2,048 candidate tokens.
- **Inference:** force one document, then jointly rank remaining documents and `STOP`; select at most five documents.

## Layout

```text
pear/
  llm_supervision/      # teacher NLL/MIV and greedy trajectory construction
  selector_finetune/    # KL-distillation dataset, model, runner, and trainer
  selector_engine/      # fixed Top-K and progressive STOP inference
  rag_workflow/         # prompt construction, answer generation, and evaluation
  evaluation/           # EM/F1 metrics
tools/                  # counterfactual augmentation and dataset filtering
scripts/                # reproducible training and evaluation entry points
configs/                # DeepSpeed configuration
```

## Installation

Python 3.10+ and CUDA-capable PyTorch are recommended.

```bash
git clone https://github.com/LoveAcFun1/PEAR.git
cd PEAR
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/pear:$PYTHONPATH"
```

`vLLM` and `DeepSpeed` should be installed with versions compatible with the local CUDA and PyTorch stack.

## Expected input

PEAR starts from a pre-retrieved candidate pool. Each JSON or JSONL example must contain a question, reference answers, and candidate passages:

```json
{
  "question": "Who directed The Godfather trilogy?",
  "answers": ["Francis Ford Coppola"],
  "ctxs": [
    {"title": "The Godfather", "text": "...", "hasanswer": false}
  ]
}
```

The reported evaluation uses the same Top-100 candidate pool for all compared selection methods. Users may provide candidates produced by any retriever as long as the schema above is preserved.

## 1. Build teacher-greedy trajectories

The initial builder computes answer NLL before and after adding each candidate, then greedily selects the candidate with the largest conditional MIV:

```bash
cd pear
python -m llm_supervision.construct_conditional_at \
  --data_path /path/to/data_middle.json \
  --output_path /path/to/greedy_depth2.json \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --task HotpotQA \
  --sample_size -1

python -m llm_supervision.continue_conditional_top5 \
  --input_path /path/to/greedy_depth2.json \
  --output_path /path/to/greedy_depth5.json \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --error_log_path /path/to/teacher_errors.jsonl \
  --completed_steps 2 \
  --max_selected_documents 5
```

The prompt construction and answer-token NLL computation are shared by both stages, so MIV is calculated consistently at every depth.

## 2. Add counterfactual evidence states

PEAR augments the teacher-greedy trajectory with two non-ideal state types:

- **hard suboptimal states:** sample a candidate ranked 2--5 by teacher MIV (30%);
- **interfering states:** sample a candidate with negative MIV (20%).

The remaining states follow the teacher-greedy trajectory. The construction script is shardable:

```bash
cd ..  # return to the repository root if you followed the commands above
python tools/construct_counterfactual_depth1_data.py \
  --input /path/to/greedy_depth5.json \
  --base-selector-data /path/to/base_selector.jsonl \
  --raw-output /path/to/shard0_raw.jsonl \
  --final-output /path/to/shard0.jsonl \
  --report /path/to/shard0_report.json \
  --error-log /path/to/shard0_errors.jsonl \
  --model-path /path/to/Qwen2.5-7B-Instruct \
  --start-index 0 \
  --end-index 10000 \
  --hard-rate 0.30 \
  --harmful-rate 0.20 \
  --seed 44
```

Run additional non-overlapping shards as needed, audit them, and merge them:

```bash
python tools/audit_counterfactual_shards.py --shards /path/to/shard*.jsonl
python tools/merge_counterfactual_shards.py \
  --base /path/to/base_selector.jsonl \
  --shards /path/to/shard0.jsonl /path/to/shard1.jsonl \
  --output /path/to/counterfactual_full.jsonl \
  --report /path/to/merge_report.json
```

The final reported dataset removes transitions whose EM changes from correct to incorrect, then samples at most 10,000 states per evidence depth:

```bash
python tools/remove_counterfactual_em_damage.py --help
python tools/sample_selector_by_depth_stop.py \
  --input /path/to/em_damage_removed.jsonl \
  --output /path/to/pear_train.jsonl \
  --report /path/to/pear_train_report.json \
  --per-depth 10000 \
  --seed 44
```

`remove_counterfactual_em_damage.py` requires the corresponding base and counterfactual EM files; run `--help` for the explicit paths.

## 3. Train the selector

The published configuration uses four GPUs, group size 25, two epochs, and global effective batch size 8:

```bash
export TRAIN_DATA=/path/to/pear_train.jsonl
export BASE_MODEL=Alibaba-NLP/gte-multilingual-reranker-base
export OUTPUT_DIR=/path/to/pear_selector
export GPUS=0,1,2,3
bash scripts/train_selector.sh
```

The training JSONL follows the standard reranker distillation format:

```json
{
  "query": "question and current evidence state",
  "pos": ["best action"],
  "neg": ["remaining actions including STOP"],
  "pos_scores": [1.8],
  "neg_scores": [1.2, 0.0]
}
```

## 4. Progressive selection and answer generation

```bash
export SELECTOR_MODEL=/path/to/pear_selector
export CANDIDATES=/path/to/test_candidates.jsonl
export GENERATOR_MODEL=/path/to/Qwen2.5-7B-Instruct
export TASK=HotpotQA
export LM_TYPE=Qwen2.5-7B-Instruct
export OUTPUT_DIR=outputs/hotpotqa
export GPU=0
bash scripts/evaluate_pear.sh
```

The script writes both `fixed_top5.jsonl` and `dynamic_stop.jsonl`, then evaluates the progressive result with the specified generator.

## Reproducibility notes

- Random seed: 44.
- Training data are built only from the HotpotQA training split.
- No test labels are used for selector training.
- The first inference step cannot select `STOP`.
- Maximum evidence size is five.
- All filesystem locations are supplied by the user; the repository contains no machine-specific paths.

## Data and model release

This code release does not redistribute benchmark corpora, language models, selector checkpoints, or generated data. Please obtain benchmark data and pretrained models from their original providers and comply with their licenses.
