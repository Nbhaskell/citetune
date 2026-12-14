# Pre-publish checklist

Phase 6, task 4. First run 2026-12-13; fixes and re-checks 2026-12-14. Repository visibility was not changed: the repository is still private.

## Result

One item fails: the reproduction steps need the CiteFlow repository, which is private (RAID D-08). Every other checked item passes.

| Item | Status | Evidence | Fix |
|---|---|---|---|
| A reader can reproduce the dev numbers | **FAIL** | The README clones `Nbhaskell/citeflow` at `v0.9-deploy-ready`; that repository is private | Make CiteFlow public after its own checklist (CiteFlow Phase 11) |
| Secrets in tree and history | PASS | gitleaks over the full history: no leaks. `.env` is ignored; `.env.example` holds a blank URL only | |
| Personal data and local paths | PASS | `tools/check_personal_info.py --all`: 86 files clean. All commits use a GitHub noreply address | |
| Ignored files | PASS | `data/`, `.venv/`, `.tools/`, `.claude/`, `CLAUDE.md`, weights and GGUF files are not tracked | |
| Large files and binaries | PASS | No images, weights or archives tracked; the largest file is a 156 KB dev run log | |
| License | PASS | MIT `LICENSE` matches the README. Qwen3 base models are Apache-2.0 (D-009). Dependency licenses in D-008 | |
| Dependency vulnerabilities | PASS (after fix) | `pip-audit` on the project venv found filelock 4.2.4 (30) and setuptools 78.1.0 (5); pinned to 4.3.0 and 84.1.0 in a7915b8, then clean. torch 2.15.0 audited by version: clean. CiteFlow venv (47 packages): clean. llama.cpp b13146 is newer than the fix of every published advisory (latest affected range `<= b8145`) | |
| Synthetic data labelled | PASS | README banner; each data report carries the synthetic-data notice | |
| Claims match evidence | PASS | Five sealed scores, the dev 126/126 and the Haiku 0.96 baseline match the scorer output in `reports/` | |
| Tests in a fresh clone | PASS | 146 tests pass in a clean clone; CI green on `main` through 2ec75bd | |
| Links and paths in README and model card | PASS | Every file path named exists | |
| Repository description and topics | PASS (after fix) | Description and 11 topics set on 2026-12-14 | |
| README status current | PASS (after fix) | Updated in b32bcda | |
| Hosted deployment hardening | Not applicable | Nothing is hosted | |
| Demo or screenshots | Not done | Command-line project; the case study and reports carry the results | Optional: a short terminal recording |

## Not checked

- A full install from scratch on a new machine (about 3 GB of PyTorch download) and a GPU rebuild of the models (about 5 hours of training).
- Real GPU power use; the README gives energy as an upper bound only.
- llama.cpp issues not published as GitHub advisories, and the CUDA and Ollama binaries outside the project folder.

## Before the repository goes public

Run this checklist again, because history and dependencies change.

## How to repeat the audits

```powershell
py -3.13 -m venv .tools\audit-venv
.tools\audit-venv\Scripts\python.exe -m pip install pip-audit
.tools\audit-venv\Scripts\pip-audit.exe --path .venv\Lib\site-packages --skip-editable
.tools\audit-venv\Scripts\pip-audit.exe --path .tools\citeflow\.venv\Lib\site-packages --skip-editable
.venv\Scripts\python.exe tools\secret_scan.py --history
.venv\Scripts\python.exe tools\check_personal_info.py --all
```

pip-audit skips the CUDA build of torch (`+cu132` is not on PyPI); audit `torch==<version>` from a requirements file with `--no-deps --disable-pip`.
