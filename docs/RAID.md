# RAID log

Risks, assumptions, issues and dependencies for CiteTune. Review at the end of each phase. Closed items stay in the table with their closing date. Decisions go in `DECISIONS.md`, not here.

Started 2026-12-10, in Phase 0. Last reviewed 2026-12-14, at the end of Phase 6.

## Risks

| Id | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R-01 | 10 GB VRAM is too small for 4B with long agent contexts | Medium | High | QLoRA, gradient checkpointing, trimmed tool results; fall back to 1.7B. Phase 3: 4B fits at 4,096 tokens with no trimming, using logits for the reply only (D-029, D-032) | Closed 2026-12-12 |
| R-02 | The model learns the synthetic layouts, not the behavior | Medium | High | New seeds, vendors and injection texts for the sealed set; error analysis by family. The three CiteFlow layouts stay the same in training and test (D-019), so layout is not tested | Open |
| R-03 | The tool-call format breaks after GGUF export, so tool calls fail silently | Medium | High | Modelfile template from the Ollama `qwen3` model; Phase 4 template check on real CiteFlow runs before scoring. The exported GGUF models scored up to 126/126 on dev and 0.95 on the sealed set through CiteFlow's unchanged runner (D-032, D-036) | Closed 2026-12-14 |
| R-04 | Overfitting to the oracle's templated reasons | Medium | Low | Ablation without reasons; the scorer does not grade reason text | Open |
| R-05 | The gain appears only on families that were over-sampled | Medium | Medium | Report per family; one family under-sampled on purpose | Open |
| R-06 | A library update breaks training on Windows | Medium | Medium | Exact pins; one training stack (PEFT + TRL) with no custom kernels | Open |
| R-07 | Training and CiteFlow's local checks compete for the GPU | Medium | Medium | Training refuses to start while Ollama has a model loaded, unless forced. Checkpoints every 40 steps and `--resume`, so a stop loses at most one interval (D-030) | Open |
| R-08 | Results are tuned to the dev set across many runs | Medium | High | Sealed set made after freezing, by a separate session, run once per model. Phase 3 used the dev set to choose data size and flag_repeat (D-032). The sealed set ran once per frozen model (D-036); dev numbers stay tuned numbers and are reported as such | Mitigated 2026-12-14 |
| R-09 | A copyleft dependency is added by mistake (Unsloth's wheel ships AGPL code) | Low | Medium | License report on every install; Unsloth not used (D-004) | Open |
| R-10 | The 4-bit merge path is used by mistake and hurts argument accuracy | Low | Medium | Export merges into the 16-bit base only | Open |
| R-11 | Disk space runs short (base models, merged copies, GGUF files) | Medium | Low | Caches and outputs in `data/`; delete merged F16 copies after quantizing | Open |
| R-12 | The CiteFlow dev set has no partial_delivery, price_higher or qty_higher scenarios, so dev-set results do not cover those families | High | Medium | Report dev results as 6 families only; the sealed set covers all 9 (D-025) | Open |

## Assumptions

| Id | Assumption | How it is checked | Status |
|---|---|---|---|
| A-01 | Code-made trajectories teach the behavior that the scorer measures | Phase 3 dev results against Phase 2 baselines: 0.09 to 0.85 for 1.7B, 0.70 to 1.00 for 4B (D-032). Sealed set: 4B 0.71 to 0.95, 1.7B 0.08 to 0.61 (D-036) | Accepted 2026-12-14 |
| A-02 | CiteFlow's runner and scorer can score a fine-tuned Ollama model with no change | Phase 4 template check and Phase 2 baseline runs; every Phase 2 to 5 run used CiteFlow's runner and scorer with no edit (D-027, D-036) | Accepted 2026-12-14 |
| A-03 | The sealed set can be run through CiteFlow's `run_one` without editing CiteFlow files | Phase 5 comparison against the CLI on one dev scenario: same header and record (D-035) | Accepted 2026-12-12 |
| A-04 | Qwen3 models are Apache-2.0 | Model cards checked 2026-12-10 (D-009) | Accepted |
| A-05 | The Ollama `qwen3` template works for a GGUF made from a fine-tuned Qwen3 | Phase 0 smoke test (one tool call parsed, 2026-12-10, D-017), then Phase 4 on real CiteFlow runs; all fine-tuned dev and sealed runs used it (D-032, D-036) | Accepted 2026-12-14 |

## Issues

| Id | Issue | Raised | Action | Status |
|---|---|---|---|---|
| I-01 | CiteFlow's runner reads only `dev` and `heldout` from its own folder, and its universe builder reads one fixed `facts.json`; training data and the sealed set need other files | 2026-12-10 | Use CiteFlow functions as a library without editing CiteFlow files (`TRD.md` section 4); check in Phases 1 and 5. Phase 1: training data built through `run_one` with facts and injections swapped in the process (D-020, D-021) | Open |
| I-02 | transformers downloads and runs Hub kernel code by default; the first smoke run did so | 2026-12-10 | Turned off with `USE_HUB_KERNELS=NO` and a test (D-015) | Closed 2026-12-10 |
| I-03 | Qwen3's Hugging Face chat template has no generation markers, so TRL cannot mask the loss to assistant tokens with its built-in option; the smoke run trained on all tokens | 2026-12-10 | Mask the loss to assistant turns in Phase 1 or 3 (own collator or a template with markers) and record the choice. Phase 1: samples are split into prompt and completion rendered as Ollama renders them (D-024); the masking itself is built in Phase 3. Phase 3: prompt tokens get the label -100 (D-028) | Closed 2026-12-12 |

## Dependencies

| Id | Dependency | Needed from | Status |
|---|---|---|---|
| D-01 | NVIDIA driver with CUDA support for PyTorch | Phase 0 | In place (driver 610.88, RTX 3080 10 GB, checked 2026-12-10) |
| D-02 | Ollama | Phase 0 | In place (0.40.21, checked 2026-12-10) |
| D-03 | CiteFlow checkout at tag `v0.9-deploy-ready` | Phase 1 | Clean clone at the tag in `.tools/citeflow` with its own venv (D-020) |
| D-04 | Hugging Face downloads of the Qwen3 base models (no account needed) | Phase 0 | Qwen3-1.7B (2026-12-10) and Qwen3-4B downloaded to `data/hf/`. qwen3:8b is used only as an Ollama baseline, so no download is needed |
| D-05 | Pinned llama.cpp release files | Phase 0 | Build b13146 fetched and checked (2026-12-10) |
| D-06 | GitHub repository and Actions | Phase 0 close | In place (first CI run passed 2026-12-10, D-018) |
| D-07 | A separate session to make the sealed set | Phase 5 | Done 2026-12-12 (D-034) |
| D-08 | CiteFlow repository public, so readers can follow the reproduction steps | Phase 6 acceptance | In place: CiteFlow made public on 2026-12-14; an anonymous clone at `v0.9-deploy-ready` works |
