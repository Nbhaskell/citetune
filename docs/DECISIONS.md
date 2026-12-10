# Decisions

Decisions the planning documents do not cover in full. Each entry says what was chosen and why. Newest last.

## Planning

### D-001. A separate repository that pins a CiteFlow tag
CiteTune is its own repository (`citetune`), not a folder inside `citeflow`. A separate repository is easier to read and publish on its own. It pins CiteFlow's tag `v0.9-deploy-ready` and uses CiteFlow's evaluation runner and scorer at that tag without changes (`TRD.md` section 4). Chosen 2026-12-10.

### D-002. The fresh sealed set belongs to CiteTune only
The sealed test set (about 100 scenarios, new seed, new invented business) is run once per CiteTune model in Phase 5 and is then spent. A future CiteFlow re-run makes its own new set. This keeps the one-run rule simple: only one project can use up the set. Chosen 2026-12-10.

### D-003. Publish code and report, not weights
The training code, data generator, seeds, settings, reports and a model card document are published. The adapter weights and GGUF files are not uploaded to Hugging Face or anywhere else; anyone can rebuild them from the code. This avoids a weights-hosting account and a weights-license review. Chosen 2026-12-10.

### D-004. PEFT + TRL as the only training stack; Unsloth not used
The scope named Unsloth as the training library with PEFT + TRL as the fallback. The license check on 2026-12-10 found that the `unsloth` 2026.12.6 wheel ships an AGPL-3.0 `studio/` package inside it and requires `unsloth_zoo` 2026.12.5 (LGPL-3.0-or-later). Both are copyleft, and the project rule is no AGPL or other copyleft. PEFT 0.22.0, TRL 1.20.0, transformers, accelerate and datasets (Apache-2.0) and bitsandbytes (MIT) are permissive, so they are the only stack. Cost: slower training and more VRAM than Unsloth's kernels; Qwen3-4B needs QLoRA and shorter contexts on 10 GB (RAID R-01). Chosen 2026-12-10.

## Phase 0

### D-005. Packages created, empty modules not; no API or web app
`TRD.md` section 3 lists the package folders. Phase 0 creates only `citetune/train/` and `citetune/export/`, which the GPU smoke test uses, each with an empty `__init__.py`. `oracle/`, `data/` and `evaluate/` are created in the phases that fill them. CiteTune is a training and evaluation project with no service of its own, so the API and web skeletons of the sibling projects are not built.

### D-006. LF line endings; assistant-instruction files untracked
`.gitattributes` sets `eol=lf` for text files and marks GGUF and safetensors files as binary. `CLAUDE.md`, `CLAUDE.local.md` and `.claude/` are git-ignored, as in the sibling projects. Weights (`*.safetensors`, `*.gguf`, `*.bin`, `*.pt`) are ignored anywhere in the tree, not only in `data/`.
