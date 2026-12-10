"""Report whether this machine is ready to train and serve CiteTune models.

Run from the repository root:  python tools/check_env.py   (add --strict to exit 1 on problems)

Uses only the standard library so it works before the virtual environment exists. It reports
problems and prints Windows install hints; it never installs anything and exits 0 unless
--strict is given, so it can never fail the test suite.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
REQUIRED_PYTHON = (3, 13)
TORCH_PROBE = "import torch; print(torch.__version__, torch.cuda.is_available())"

PYTHON_HINT = "winget install --id Python.Python.3.13  (the project needs Python 3.13)"
GPU_HINT = "Install or update the NVIDIA driver (nvidia.com/drivers); nvidia-smi must run"
VENV_HINT = (
    "py -3.13 -m venv .venv, then .venv\\Scripts\\python.exe -m pip install -r "
    "requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cu132"
)
TORCH_HINT = (
    "Reinstall the CUDA build: .venv\\Scripts\\python.exe -m pip install --force-reinstall "
    "torch --index-url https://download.pytorch.org/whl/cu132 (version from requirements.txt)"
)
LLAMA_HINT = ".venv\\Scripts\\python.exe tools\\llama_cpp.py --fetch"
CITEFLOW_TAG = "v0.9-deploy-ready"  # same as citetune/data/plan.py; this file stays stdlib-only
CITEFLOW_HINT = (
    f"git clone --branch {CITEFLOW_TAG} <CiteFlow repository> .tools\\citeflow, then in it: "
    "py -3.13 -m venv .venv and .venv\\Scripts\\python.exe -m pip install -r requirements.txt"
)
OLLAMA_INSTALL_HINT = "winget install --id Ollama.Ollama"
OLLAMA_START_HINT = "Ollama is installed but not answering. Start the Ollama app, or: ollama serve"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    hint: str = ""


@dataclass(frozen=True)
class Probes:
    """Everything that touches the machine, so tests can replace it."""

    which: Callable[[str], str | None]
    exists: Callable[[str], bool]
    run: Callable[[list[str]], str]
    fetch_json: Callable[[str], Mapping[str, object]]
    python_version: tuple[int, int, int]
    venv_python: str
    llama_quantize: str
    llama_convert: str
    citeflow_dir: str
    citeflow_python: str


def _run(args: list[str]) -> str:
    done = subprocess.run(args, capture_output=True, text=True, timeout=60, check=True)
    return (done.stdout + done.stderr).strip()


def _fetch_json(url: str) -> dict[str, object]:
    if not url.startswith(("http://", "https://")):
        raise ValueError("CITETUNE_OLLAMA_URL must start with http:// or https://")
    with urllib.request.urlopen(url, timeout=3) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        raise ValueError("unexpected reply")
    return data


def default_probes() -> Probes:
    info = sys.version_info
    venv = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    tools = ROOT / ".tools" / "llama.cpp"
    citeflow = ROOT / ".tools" / "citeflow"
    quantize = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    return Probes(
        which=shutil.which,
        exists=os.path.exists,
        run=_run,
        fetch_json=_fetch_json,
        python_version=(info.major, info.minor, info.micro),
        venv_python=str(venv),
        llama_quantize=str(tools / "bin" / quantize),
        llama_convert=str(tools / "src" / "convert_hf_to_gguf.py"),
        citeflow_dir=str(citeflow),
        citeflow_python=str(citeflow / ".venv" / venv.relative_to(ROOT / ".venv")),
    )


def load_dotenv(path: Path) -> dict[str, str]:
    """Read KEY=VALUE lines. Blank values are skipped, like the settings do."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip("\"'").strip()
        if key.strip() and value:
            values[key.strip()] = value
    return values


def _check_python(probes: Probes) -> Check:
    major, minor, micro = probes.python_version
    found = f"{major}.{minor}.{micro}"
    if (major, minor) == REQUIRED_PYTHON:
        return Check("Python", True, found)
    return Check("Python", False, f"{found} (need 3.13)", PYTHON_HINT)


def _check_gpu(probes: Probes) -> Check:
    smi = probes.which("nvidia-smi")
    if not smi:
        return Check("NVIDIA GPU", False, "nvidia-smi not found", GPU_HINT)
    query = "--query-gpu=name,driver_version,memory.total"
    try:
        line = probes.run([smi, query, "--format=csv,noheader"]).splitlines()[0]
    except Exception as error:
        return Check("NVIDIA GPU", False, f"nvidia-smi failed ({type(error).__name__})", GPU_HINT)
    name, driver, memory = (part.strip() for part in line.split(",", 2))
    return Check("NVIDIA GPU", True, f"{name}, driver {driver}, {memory}")


def _check_torch(probes: Probes) -> Check:
    if not probes.exists(probes.venv_python):
        return Check("PyTorch CUDA", False, "no .venv", VENV_HINT)
    try:
        version, cuda = probes.run([probes.venv_python, "-c", TORCH_PROBE]).split()[-2:]
    except Exception as error:
        return Check("PyTorch CUDA", False, f"torch not usable ({type(error).__name__})", VENV_HINT)
    if cuda != "True":
        return Check("PyTorch CUDA", False, f"torch {version} without CUDA", TORCH_HINT)
    return Check("PyTorch CUDA", True, f"torch {version}, CUDA available")


def _check_llama_cpp(probes: Probes) -> Check:
    missing = [p for p in (probes.llama_quantize, probes.llama_convert) if not probes.exists(p)]
    if missing:
        return Check("llama.cpp tools", False, "not fetched into .tools/", LLAMA_HINT)
    return Check("llama.cpp tools", True, "converter and llama-quantize in .tools/")


def _check_citeflow(probes: Probes) -> Check:
    """The checkout that training data is built in (D-020): at the tag, with its own venv."""
    if not probes.exists(probes.citeflow_dir):
        return Check("CiteFlow checkout", False, "not in .tools/citeflow", CITEFLOW_HINT)
    try:
        tag = probes.run(["git", "-C", probes.citeflow_dir, "describe", "--tags", "--exact-match"])
    except Exception:
        tag = "no tag"
    if tag != CITEFLOW_TAG:
        return Check("CiteFlow checkout", False, f"at {tag}, need {CITEFLOW_TAG}", CITEFLOW_HINT)
    if not probes.exists(probes.citeflow_python):
        return Check("CiteFlow checkout", False, "no .venv in the checkout", CITEFLOW_HINT)
    return Check("CiteFlow checkout", True, f"at {CITEFLOW_TAG}, with its own .venv")


def _check_ollama(env: Mapping[str, str], probes: Probes) -> Check:
    url = env.get("CITETUNE_OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    try:
        models = probes.fetch_json(f"{url}/api/tags").get("models")
        if not isinstance(models, list):
            raise ValueError("unexpected reply")
    except Exception as error:
        hint = OLLAMA_START_HINT if probes.which("ollama") else OLLAMA_INSTALL_HINT
        return Check("Ollama", False, f"not reachable at {url} ({type(error).__name__})", hint)
    return Check("Ollama", True, f"reachable at {url}; {len(models)} models pulled")


def run_checks(env: Mapping[str, str], probes: Probes) -> list[Check]:
    return [
        _check_python(probes),
        _check_gpu(probes),
        _check_torch(probes),
        _check_llama_cpp(probes),
        _check_citeflow(probes),
        _check_ollama(env, probes),
    ]


def render_report(checks: Sequence[Check]) -> str:
    title = "CiteTune environment check"
    lines = [title, "=" * len(title), ""]
    for check in checks:
        status = "[ok]" if check.ok else "[missing]"
        lines.append(f"{status:<10}{check.name:<18}{check.detail}")
    problems = [c for c in checks if not c.ok]
    if problems:
        lines += ["", "How to fix", "----------"]
        lines += [f"{c.name}: {c.hint}" for c in problems if c.hint]
    else:
        lines += ["", "Everything needed for the current phase is in place."]
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    probes: Probes | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Check the CiteTune development environment.")
    parser.add_argument("--strict", action="store_true", help="exit 1 if anything is missing")
    args = parser.parse_args(argv)
    if env is None:
        env = {**load_dotenv(ROOT / ".env"), **os.environ}
    checks = run_checks(env, probes or default_probes())
    print(render_report(checks))
    return 1 if args.strict and any(not c.ok for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
