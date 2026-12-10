"""CiteTune: LoRA fine-tuning of a small local model for CiteFlow's agent task."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Keep Hugging Face downloads inside the project (git-ignored), not in the user profile.
os.environ.setdefault("HF_HOME", str(DATA / "hf"))
# Never download and run kernel code from the Hugging Face Hub (on by default in transformers).
os.environ["USE_HUB_KERNELS"] = "NO"
