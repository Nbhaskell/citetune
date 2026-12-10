"""Merge a LoRA adapter into the 16-bit base, convert to GGUF, quantize once, load in Ollama.

The merge is always into the 16-bit base: merging into a 4-bit base and quantizing again is
reported to hurt tool-argument accuracy (docs/TRD.md section 7).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from citetune import ROOT

LLAMA = ROOT / ".tools" / "llama.cpp"
CONVERTER = LLAMA / "src" / "convert_hf_to_gguf.py"
QUANTIZE = LLAMA / "bin" / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
MODELFILE_TEMPLATE = ROOT / "modelfiles" / "qwen3.Modelfile"
QUANT = "Q4_K_M"


def merge(base_model: str, revision: str, adapter: Path, out_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(base_model, revision=revision, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(out_dir))
    AutoTokenizer.from_pretrained(base_model, revision=revision).save_pretrained(str(out_dir))
    return out_dir


def convert_command(merged: Path, f16: Path) -> list[str]:
    return [sys.executable, str(CONVERTER), str(merged), "--outtype", "f16", "--outfile", str(f16)]


def quantize_command(f16: Path, quantized: Path) -> list[str]:
    return [str(QUANTIZE), str(f16), str(quantized), QUANT]


def render_modelfile(gguf: Path, template: str) -> str:
    """The tracked Qwen3 template with a FROM line for this GGUF."""
    body = "\n".join(line for line in template.splitlines() if not line.startswith("#"))
    return f"FROM {gguf.resolve()}\n{body.strip()}\n"


def write_modelfile(path: Path, gguf: Path) -> Path:
    """LF line ends: Ollama keeps a CR in the template, which changes the prompt text."""
    template = MODELFILE_TEMPLATE.read_text(encoding="utf-8")
    path.write_text(render_modelfile(gguf, template), encoding="utf-8", newline="\n")
    return path


def export(merged: Path, out_dir: Path, ollama_name: str) -> Path:
    """Convert, quantize and create the Ollama model. Returns the quantized GGUF path."""
    f16 = out_dir / "model-f16.gguf"
    quantized = out_dir / f"model-{QUANT}.gguf"
    env = {**os.environ, "PYTHONPATH": str(LLAMA / "src" / "gguf-py")}
    subprocess.run(convert_command(merged, f16), check=True, env=env)
    subprocess.run(quantize_command(f16, quantized), check=True)
    f16.unlink()  # the F16 copy is large and not needed after quantizing (RAID R-11)
    modelfile = write_modelfile(out_dir / "Modelfile", quantized)
    subprocess.run(["ollama", "create", ollama_name, "-f", str(modelfile)], check=True)
    return quantized
