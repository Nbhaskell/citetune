"""check_env must report problems, never raise them, and never touch the machine in tests."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from tools.check_env import Check, Probes, load_dotenv, main, render_report, run_checks

SMI = "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"
VENV = "VENV/python.exe"
TORCH = f"{VENV} -c import torch; print(torch.__version__, torch.cuda.is_available())"
QUANTIZE = "TOOLS/llama-quantize.exe"
CONVERT = "TOOLS/convert_hf_to_gguf.py"
CITEFLOW = "CF"
CF_PYTHON = "CF/.venv/python.exe"
CF_TAG = "git -C CF describe --tags --exact-match"


def make_probes(
    *,
    on_path: dict[str, str] | None = None,
    existing: set[str] | None = None,
    commands: dict[str, str] | None = None,
    tags: Mapping[str, object] | None = None,
    python: tuple[int, int, int] = (3, 13, 1),
) -> Probes:
    on_path = on_path or {}
    existing = existing or set()
    commands = commands or {}

    def run(args: list[str]) -> str:
        key = " ".join(args)
        if key not in commands:
            raise FileNotFoundError(args[0])
        return commands[key]

    def fetch_json(url: str) -> Mapping[str, object]:
        assert url.endswith("/api/tags")
        if tags is None:
            raise ConnectionRefusedError("refused")
        return tags

    return Probes(
        which=lambda name: on_path.get(name),
        exists=lambda path: path in existing,
        run=run,
        fetch_json=fetch_json,
        python_version=python,
        venv_python=VENV,
        llama_quantize=QUANTIZE,
        llama_convert=CONVERT,
        citeflow_dir=CITEFLOW,
        citeflow_python=CF_PYTHON,
    )


def healthy_probes() -> Probes:
    return make_probes(
        on_path={"nvidia-smi": "nvidia-smi", "ollama": "ollama"},
        existing={VENV, QUANTIZE, CONVERT, CITEFLOW, CF_PYTHON},
        commands={
            SMI: "NVIDIA GeForce RTX 3080, 610.88, 10240 MiB",
            TORCH: "2.15.0+cu132 True",
            CF_TAG: "v0.9-deploy-ready",
        },
        tags={"models": [{"name": "qwen3:8b"}]},
    )


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {c.name: c for c in checks}


def test_everything_present_reports_ok() -> None:
    checks = by_name(run_checks({}, healthy_probes()))
    assert all(c.ok for c in checks.values()), checks
    assert "RTX 3080" in checks["NVIDIA GPU"].detail
    assert "cu132" in checks["PyTorch CUDA"].detail


def test_missing_gpu_driver_gives_a_hint() -> None:
    check = by_name(run_checks({}, make_probes()))["NVIDIA GPU"]
    assert not check.ok
    assert "driver" in check.hint.lower()


def test_torch_without_cuda_is_not_ok() -> None:
    probes = make_probes(existing={VENV}, commands={TORCH: "2.15.0+cpu False"})
    check = by_name(run_checks({}, probes))["PyTorch CUDA"]
    assert not check.ok
    assert "cu132" in check.hint


def test_missing_venv_says_how_to_create_it() -> None:
    check = by_name(run_checks({}, make_probes()))["PyTorch CUDA"]
    assert not check.ok
    assert "venv" in check.hint


def test_missing_llama_cpp_tools_give_the_fetch_command() -> None:
    check = by_name(run_checks({}, make_probes()))["llama.cpp tools"]
    assert not check.ok
    assert "llama_cpp.py --fetch" in check.hint


@pytest.mark.parametrize(
    ("existing", "tag", "detail"),
    [
        (set(), "v0.9-deploy-ready", "not in .tools/citeflow"),
        ({CITEFLOW, CF_PYTHON}, "v1.0", "at v1.0, need v0.9-deploy-ready"),
        ({CITEFLOW, CF_PYTHON}, None, "at no tag, need v0.9-deploy-ready"),
        ({CITEFLOW}, "v0.9-deploy-ready", "no .venv in the checkout"),
    ],
)
def test_citeflow_checkout_problems(existing: set[str], tag: str | None, detail: str) -> None:
    commands = {CF_TAG: tag} if tag else {}
    check = by_name(run_checks({}, make_probes(existing=existing, commands=commands)))
    assert check["CiteFlow checkout"].detail == detail
    assert "git clone --branch v0.9-deploy-ready" in check["CiteFlow checkout"].hint


def test_ollama_unreachable_when_not_installed() -> None:
    check = by_name(run_checks({}, make_probes()))["Ollama"]
    assert not check.ok
    assert "winget install" in check.hint


def test_ollama_installed_but_not_running_says_to_start_it() -> None:
    check = by_name(run_checks({}, make_probes(on_path={"ollama": "ollama"})))["Ollama"]
    assert not check.ok
    assert "start" in check.hint.lower()


def test_ollama_url_setting_is_used() -> None:
    env = {"CITETUNE_OLLAMA_URL": "http://127.0.0.1:9999"}
    check = by_name(run_checks(env, healthy_probes()))["Ollama"]
    assert "9999" in check.detail


def test_malformed_ollama_reply_is_reported_not_raised() -> None:
    probes = make_probes(tags={"models": "nope"})
    assert not by_name(run_checks({}, probes))["Ollama"].ok


def test_wrong_python_version_is_flagged() -> None:
    check = by_name(run_checks({}, make_probes(python=(3, 11, 9))))["Python"]
    assert not check.ok
    assert "3.13" in check.hint


def test_report_lists_hints_only_for_failures() -> None:
    report = render_report(run_checks({}, make_probes()))
    assert "[missing]" in report
    assert "How to fix" in report
    assert "How to fix" not in render_report(run_checks({}, healthy_probes()))


def test_main_exits_zero_unless_strict(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([], env={}, probes=make_probes()) == 0
    assert "CiteTune environment check" in capsys.readouterr().out
    assert main(["--strict"], env={}, probes=make_probes()) == 1
    assert main(["--strict"], env={}, probes=healthy_probes()) == 0


def test_load_dotenv_reads_simple_lines(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        '# comment\nCITETUNE_OLLAMA_URL="http://127.0.0.1:1"\nEMPTY=\nnot a pair\n',
        encoding="utf-8",
    )
    assert load_dotenv(path) == {"CITETUNE_OLLAMA_URL": "http://127.0.0.1:1"}
    assert load_dotenv(tmp_path / "nope.env") == {}
