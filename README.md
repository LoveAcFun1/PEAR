# PEAR: Progressive Evidence Acquisition for Retrieval-Augmented Generation

## Input

Use one JSONL record per question with `question`, `answers` (a list of strings), and `ctxs` (passages with `title` and `text`). Supply the normalized `sparse_norm` and `contriever_norm` scores on each passage or provide the passages already ranked by their mean. PEAR takes the top 100 passages from the December 20, 2018 DPR/Contriever English Wikipedia corpus.

| File | Split |
| --- | --- |
| data/HotpotQA.train.jsonl | 29,465 training records |
| data/HotpotQA.jsonl | 500 validation questions |
| data/2WikiMultiHopQA.jsonl | 500 validation questions |
| data/WebQuestions.jsonl | 2,032 test questions |
| data/SQuAD.jsonl | 10,570 evaluation questions |

## Run

```bash
python -m pip install -r requirements.txt
GPU=0 bash scripts/build_data.sh
GPUS=0,1,2,3 bash scripts/train_selector.sh
GPU=0 bash scripts/evaluate_pear.sh
```

The Qwen2.5 teacher scores greedy and counterfactual states. Each training group contains the highest-MIV document, 23 other unselected documents sampled without replacement, and STOP. The GTE selector learns the distribution over these 25 actions by KL distillation.

Each dataset uses one selection pass shared by the three generators. Predictions and metrics are written to `outputs/eval/<dataset>/<generator>/`. Model paths can be set via `TEACHER_MODEL`, `BASE_MODEL`, `SELECTOR_MODEL`, `QWEN25`, `LLAMA31`, and `QWEN3`.
