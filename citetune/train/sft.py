"""Supervised LoRA or QLoRA fine-tuning with PEFT + TRL.

Phase 0 passes a JSONL file of chat examples; Phase 3 passes prompt-completion rows from
citetune.train.render, so TRL puts the loss on the completion only (RAID I-03).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.trainer_utils import get_last_checkpoint
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer


def tail_loss(
    logits: torch.Tensor, labels: torch.Tensor, num_items: torch.Tensor | int | None = None
) -> torch.Tensor:
    """Next-token loss when `logits` hold only the last K positions of the sequence. Equal to the
    full-sequence loss as long as every labelled token is in the last K - 1 positions."""
    k, vocab = logits.shape[1], logits.shape[2]
    target = labels[:, labels.shape[1] - k + 1 :]
    total = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, vocab),
        target.reshape(-1).to(logits.device),
        ignore_index=-100,
        reduction="sum",
    )
    count = num_items if num_items is not None else (target != -100).sum()
    return total / count


class TailLossTrainer(SFTTrainer):
    """Computes logits only from the first labelled token on (`logits_to_keep`). With the loss on
    the reply only, this skips the vocabulary logits of the prompt, which do not fit in 10 GB."""

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, object]:
        labels = inputs["labels"]
        first = int((labels != -100).any(dim=0).nonzero().min())
        forward = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**forward, logits_to_keep=labels.shape[1] - first + 1)
        loss = tail_loss(outputs.logits, labels, num_items_in_batch)
        return (loss, outputs) if return_outputs else loss


@dataclass(frozen=True)
class TrainSettings:
    base_model: str
    revision: str
    data: Path
    out_dir: Path
    max_steps: int = 10
    epochs: float | None = None  # when set, train this many epochs instead of max_steps
    learning_rate: float = 2e-4
    lora_r: int = 8
    lora_alpha: int = 16
    max_length: int = 1024
    grad_accum: int = 1
    qlora: bool = False
    eval_steps: int = 0
    logging_steps: int = 1
    seed: int = 0
    save_steps: int = 0  # checkpoint every N optimizer steps; 0 saves none


def train(
    settings: TrainSettings,
    rows: Sequence[dict[str, str]] | None = None,
    eval_rows: Sequence[dict[str, str]] | None = None,
    resume: bool = False,
) -> Path:
    """Train a LoRA adapter and save it with its settings and loss log. With `resume`, continue
    from the last checkpoint in out_dir/checkpoints if there is one."""
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.revision)
    quant = None
    if settings.qlora:
        quant = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model,
        revision=settings.revision,
        dtype=torch.bfloat16,
        device_map="cuda",
        quantization_config=quant,
    )
    if rows is None:
        dataset = load_dataset("json", data_files=str(settings.data), split="train")
    else:
        dataset = Dataset.from_list(list(rows))
    evaluate = bool(eval_rows) and settings.eval_steps > 0
    trainer_class = SFTTrainer if rows is None else TailLossTrainer
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        eval_dataset=Dataset.from_list(list(eval_rows)) if evaluate and eval_rows else None,
        peft_config=LoraConfig(
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=str(settings.out_dir / "checkpoints"),
            max_steps=-1 if settings.epochs else settings.max_steps,
            num_train_epochs=settings.epochs or 1.0,
            learning_rate=settings.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=settings.grad_accum,
            gradient_checkpointing=True,
            bf16=True,
            max_length=settings.max_length,
            logging_steps=settings.logging_steps,
            eval_strategy="steps" if evaluate else "no",
            eval_steps=settings.eval_steps or None,
            save_strategy="steps" if settings.save_steps else "no",
            save_steps=settings.save_steps or 500,
            save_total_limit=1,
            report_to="none",
            seed=settings.seed,
        ),
    )
    last = get_last_checkpoint(str(settings.out_dir / "checkpoints")) if resume else None  # type: ignore[no-untyped-call]
    if last:
        print(f"Resuming from {last}")
    trainer.train(resume_from_checkpoint=last)
    adapter = settings.out_dir / "adapter"
    trainer.save_model(str(adapter))
    history = trainer.state.log_history
    record = {
        **{k: str(v) for k, v in asdict(settings).items()},
        "loss": [[e["step"], e["loss"]] for e in history if "loss" in e],
        "eval_loss": [[e["step"], e["eval_loss"]] for e in history if "eval_loss" in e],
        "steps": trainer.state.global_step,
        "torch": torch.__version__,
    }
    (settings.out_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return adapter
