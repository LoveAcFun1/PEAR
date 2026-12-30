import json
import math
import re
import string
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

SEED = 44
POOL = 100
DEPTHS = 5
DOCS = 24
SCALE = 0.5
QUERY_LIMIT = 1024
PASSAGE_LIMIT = 2048
STOP = "[STOP]\nThe current evidence is sufficient; do not add another document."
TEACHER = "Qwen/Qwen2.5-7B-Instruct"
SELECTOR = "Alibaba-NLP/gte-multilingual-reranker-base"
SELECTOR_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
TASKS = ("HotpotQA", "2WikiMultiHopQA", "WebQuestions", "SQuAD")
SYSTEM = (
    "You are a helpful, respectful and honest assistant. Always answer as helpfully "
    "as possible, while being factually coherent. If you don't know the answer to a "
    "question, please don't share false information."
)
Row = dict[str, Any]


def selector_revision(model: str) -> str | None:
    if model == SELECTOR and not Path(model).is_dir():
        return SELECTOR_REVISION
    return None


def read_pool(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            if not isinstance(row["question"], str) or not row["question"].strip():
                raise ValueError(f"Missing question at line {number}")
            docs = row["ctxs"]
            if not isinstance(docs, list) or len(docs) < POOL:
                raise ValueError(f"Expected {POOL} retrieved passages at line {number}")
            if any("sparse_norm" in d or "contriever_norm" in d for d in docs):
                scores = [
                    (float(d["sparse_norm"]) + float(d["contriever_norm"])) / 2
                    for d in docs
                ]
                if not all(map(math.isfinite, scores)):
                    raise ValueError(f"Non-finite retrieval score at line {number}")
                docs = [
                    docs[i]
                    for i in sorted(
                        range(len(docs)), key=scores.__getitem__, reverse=True
                    )
                ]
            row["ctxs"] = [
                {"title": d["title"], "text": d["text"]} for d in docs[:POOL]
            ]
            yield row


def prompt(question: str, docs: list[Row], *, generation: bool = False) -> str:
    instruction = (
        "### Instruction:\nAnswer the question below concisely in a few words."
        f"\n\n### Input:\n{question}\n"
    )
    if not docs:
        return instruction
    if generation:
        evidence = "\n\n".join(
            f"Passage #{i}{doc['title']}\nPassage #{i}{doc['text']}"
            for i, doc in enumerate(docs, 1)
        )
    else:
        evidence = "".join(
            f"Passage #{i}  title:{doc['title']}\nPassage #{i}  text:{doc['text']}\n\n"
            for i, doc in enumerate(docs, 1)
        )
    return evidence + "\n\n" + instruction


def chat(tokenizer: Any, query: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_pairs(tokenizer: Any, query: str, passages: list[str]) -> list[Row]:
    ids = tokenizer.encode(query, add_special_tokens=False, verbose=False)[
        -QUERY_LIMIT:
    ]
    limit = min(
        PASSAGE_LIMIT,
        QUERY_LIMIT
        + PASSAGE_LIMIT
        - len(ids)
        - tokenizer.num_special_tokens_to_add(pair=True),
    )
    docs = tokenizer(
        passages, add_special_tokens=False, truncation=True, max_length=limit
    )
    return [
        tokenizer.prepare_for_model(ids, doc, padding=False, verbose=False)
        for doc in docs["input_ids"]
    ]


def normalize(text: str) -> list[str]:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def metrics(prediction: str, references: list[str]) -> tuple[int, float]:
    if not isinstance(references, list) or not references:
        raise ValueError("Expected a nonempty list of answers")
    tokens = normalize(prediction)
    em, f1 = 0, 0.0
    for answer in references:
        gold = normalize(answer)
        if not gold:
            continue
        if f" {' '.join(gold)} " in f" {' '.join(tokens)} ":
            em = 1
        overlap = sum((Counter(tokens) & Counter(gold)).values())
        f1 = max(f1, 2 * overlap / (len(tokens) + len(gold)))
    return em, f1


@torch.inference_mode()
def generate(model: Any, tokenizer: Any, queries: list[str]) -> list[str]:
    prompts = [chat(tokenizer, q) for q in queries]
    batch = tokenizer(
        prompts,
        padding=True,
        add_special_tokens=False,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    ids = model.generate(
        **batch.to(model.device),
        do_sample=False,
        num_beams=1,
        max_new_tokens=2048,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(
        ids[:, batch["input_ids"].size(1) :], skip_special_tokens=True
    )
