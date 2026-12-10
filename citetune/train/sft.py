"""Supervised LoRA fine-tuning with PEFT + TRL on chat examples with tool calls."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer


@dataclass(frozen=True)
class TrainSettings:
    base_model: str
    revision: str
    data: Path
    out_dir: Path
    max_steps: int = 10
    learning_rate: float = 2e-4
    lora_r: int = 8
    lora_alpha: int = 16
    max_length: int = 1024
    seed: int = 0


def train(settings: TrainSettings) -> Path:
    """Train a LoRA adapter on the 16-bit base and save it with its settings and loss log."""
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.revision)
    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model, revision=settings.revision, dtype=torch.bfloat16, device_map="cuda"
    )
    dataset = load_dataset("json", data_files=str(settings.data), split="train")
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=str(settings.out_dir / "checkpoints"),
            max_steps=settings.max_steps,
            learning_rate=settings.learning_rate,
            per_device_train_batch_size=1,
            gradient_checkpointing=True,
            bf16=True,
            max_length=settings.max_length,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            seed=settings.seed,
        ),
    )
    trainer.train()
    adapter = settings.out_dir / "adapter"
    trainer.save_model(str(adapter))
    record = {
        **{k: str(v) for k, v in asdict(settings).items()},
        "loss": [e["loss"] for e in trainer.state.log_history if "loss" in e],
        "torch": torch.__version__,
    }
    (settings.out_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return adapter
