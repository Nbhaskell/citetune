"""The pinned CiteFlow checkout in .tools/citeflow (D-020). Standard library only, so both the
project venv and CiteFlow's venv can import it."""

from __future__ import annotations

import os
import subprocess

from citetune import ROOT
from citetune.data.plan import CITEFLOW_TAG

CITEFLOW = ROOT / ".tools" / "citeflow"
CITEFLOW_PYTHON = CITEFLOW / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def check_checkout() -> str:
    """The pinned tag's commit, or an error when the checkout is not at the tag or is changed."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=CITEFLOW, capture_output=True, text=True)
        return done.stdout.strip()

    head, tagged = git("rev-parse", "HEAD"), git("rev-parse", f"{CITEFLOW_TAG}^{{commit}}")
    if not head or head != tagged:
        raise SystemExit(f"{CITEFLOW} is not at tag {CITEFLOW_TAG}.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{CITEFLOW} has local changes.")
    return head
