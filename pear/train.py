import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer import Trainer

from .common import DOCS, SEED, SELECTOR, STOP, Row, encode_pairs, selector_revision


class States(torch.utils.data.Dataset):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offsets = []
        with path.open("rb") as source:
            size = path.stat().st_size
            while (offset := source.tell()) < size:
                self.offsets.append(offset)
                source.readline()
        if not self.offsets:
            raise ValueError("Empty training file")

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, index: int) -> Row:
        with self.path.open("rb") as source:
            source.seek(self.offsets[index])
            row = json.loads(source.readline())
        docs, scores = row["passages"], row["scores"]
        if (
            len(docs) != DOCS + 1
            or len(scores) != len(docs)
            or docs[-1] != STOP
            or STOP in docs[:-1]
            or scores[-1] != 0
            or not all(map(math.isfinite, scores))
            or scores[0] != max(scores[:-1])
        ):
            raise ValueError(f"Invalid distillation group at index {index}")
        return row


class DistillationTrainer(Trainer):
    def compute_loss(
        self,
        model: Any,
        inputs: Row,
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> Any:
        scores = inputs.pop("scores").float()
        output = model(**inputs, return_dict=True)
        logits = output.logits.float().reshape_as(scores)
        loss = F.kl_div(
            F.log_softmax(logits, dim=1),
            F.softmax(scores, dim=1),
            reduction="batchmean",
        )
        return (loss, output) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=SELECTOR)
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        raise ValueError("Launch selector training with four workers")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    set_seed(SEED)
    training = TrainingArguments(
        output_dir=str(args.output),
        seed=SEED,
        deepspeed=str(
            Path(__file__).resolve().parents[1] / "configs/ds_z0_config.json"
        ),
        learning_rate=1e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        gradient_checkpointing=True,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        save_strategy="epoch",
        logging_steps=1,
        report_to="none",
    )
    revision = selector_revision(args.model)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=revision, trust_remote_code=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=revision,
        num_labels=1,
        trust_remote_code=True,
    )
    model.enable_input_require_grads()

    def collate(rows: list[Row]) -> Row:
        pairs = [
            pair
            for row in rows
            for pair in encode_pairs(tokenizer, row["query"], row["passages"])
        ]
        batch = tokenizer.pad(
            pairs,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
            verbose=False,
        )
        batch["scores"] = torch.tensor(
            [row["scores"] for row in rows], dtype=torch.float32
        )
        return dict(batch)

    trainer = DistillationTrainer(
        model=model,
        args=training,
        processing_class=tokenizer,
        train_dataset=States(args.input),
        data_collator=collate,
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train()
    trainer.save_model(str(args.output))


if __name__ == "__main__":
    main()
