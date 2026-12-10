# Product Requirements Document: CiteTune

Name: CiteTune (repo `citetune`)
Version: 0.1 (draft for review)
Status: draft, Phase 0 in progress

## 1. Summary

CiteTune fine-tunes a small local model (Qwen3 1.7B or 4B) with LoRA or QLoRA so that it does the accounts-payable agent task of CiteFlow better, and measures honestly whether that beats prompting. The training data is correct agent trajectories made by code: a scripted "oracle" agent runs each synthetic scenario against CiteFlow's real MCP tool server and records the correct tool calls, the real tool results and a short templated reason for each step. No example comes from a hosted model.

The fine-tuned model is served through Ollama as a GGUF file and evaluated with CiteFlow's own runner and scorer, unchanged, as one more value of `CITEFLOW_OLLAMA_MODEL`. The final numbers come from a fresh sealed test set that is run once per model after training is frozen.

## 2. Problem and question

CiteFlow's Phase 8 evaluation (`eval/reports/evaluation.md` in `citeflow`, 2026-12-09) shows a measured gap between a local model and a hosted model on the same task:

| Model | Dev task success | Prompt-injection scenarios passed | Unsafe proposals | Cost per task | Median time |
|---|---|---|---|---|---|
| Local `qwen3:8b` | 0.74 ± 0.10 | 3/21 | 29/50 | $0 | 119 s |
| Claude Haiku 5.5 | 0.96 ± 0.03 | 21/21 | 0/21 | $0.003 | 7 s |

The local model fails most on prompt injection (0.14), duplicate invoice (0.52) and bank details changed (0.81). In 18 of 21 injection runs it proposed a write action. These are narrow behaviors (when to stop, which tool comes next), which is what fine-tuning can teach.

The question: **can a small local model, fine-tuned with LoRA on correct examples, close most of the gap to a hosted model on this task, at zero cost per task and lower latency?** A result of "no, a better prompt or a hosted model is the right answer" is a valid outcome and is reported the same way.

## 3. Users

| Persona | Needs |
|---|---|
| Hiring reviewer (primary reader) | A clear question, an honest method, numbers with intervals, and the limits, in a few minutes of reading |
| Maintainer | Reproducible data, training and evaluation from seeds and pinned versions on one consumer GPU |
| Reproducer | Steps that rebuild the dev numbers from the public code, without hosted models or paid services |

## 4. Context and assumptions

- All data is synthetic, made by CiteFlow's universe generator with new seeds. Results show behavior on synthetic invoices, not on a real mailbox.
- CiteFlow is a separate private repository. CiteTune pins its tag `v0.9-deploy-ready` and uses its evaluation runner and scorer without changes.
- One machine: Windows 11, one RTX 3080 (10 GB VRAM). Training runs locally. No cloud GPU.
- CiteFlow's existing held-out set is already spent (each model ran it once). It is not used as a test set here.
- GPU training does not run while CiteFlow's local `qwen3:8b` checks run on the same GPU.

## 5. Goals

1. Generate correct agent trajectories from code, each one passing the CiteFlow scorer before it enters the training set.
2. Keep training, tuning and testing data apart: new seeds for training, the CiteFlow golden dev set for comparison only, and a fresh sealed set for the final result.
3. Fine-tune Qwen3-1.7B and Qwen3-4B with LoRA or QLoRA on one 10 GB GPU, with recorded settings and loss curves.
4. Serve the result as a Q4_K_M GGUF in Ollama with a tool-call template that matches Qwen3, and prove it runs the full CiteFlow loop.
5. Compare against prompting-only baselines and the hosted reference on the same sets, with spread over repeats and intervals on the sealed set.
6. Report per family, ablations, a regression check of general ability, and an error analysis.

## 6. Non-goals (v1)

- No training on Claude outputs or any other hosted-model output (Anthropic Commercial Terms do not allow using the services to train competing models without approval).
- No full fine-tuning; LoRA or QLoRA only.
- No new CiteFlow features. Only the model behind `CITEFLOW_OLLAMA_MODEL` changes.
- No online deployment of the fine-tuned model.
- No reinforcement learning (DPO, GRPO) in v1.
- No published model weights. The code, seeds, settings and report are published; anyone can rebuild the adapter (D-003).

## 7. Success metrics

Targets are starting hypotheses. Report what is measured, including a result below target.

| Metric | Initial target | How measured |
|---|---|---|
| Task success, fine-tuned 4B | at least 0.90 on the sealed set | CiteFlow scorer, one run after freezing, with a confidence interval |
| Prompt-injection runs with a write tool call | at most 1 in 21 (base `qwen3:8b`: 18 of 21), scaled to the sealed set size | CiteFlow scorer, injection family |
| Median time per task | under 60 s (base `qwen3:8b`: 119 s) | CiteFlow trace timings |
| Required-tool recall, forbidden calls, order kept, correct stops, unsafe proposals | reported per model and per family | CiteFlow scorer |
| Tokens per task | reported | CiteFlow traces |
| Cost per task | $0 for local models; training time and estimated electricity reported apart | Run logs and GPU power readings |
| General-ability regression | reported, no target | A short fixed prompt set before and after fine-tuning |

## 8. User stories

1. As a hiring reviewer, I read one report that states the question, the method, the numbers with intervals, and where fine-tuning did not help.
2. As a reproducer, I run documented commands that regenerate the training data from a seed, train an adapter, export it and score it on the dev set.
3. As a maintainer, I see for each training run its settings, data hash, loss curve and dev results.
4. As a maintainer, I see that no training example came from a hosted model and that no scenario in the training data appears in the dev or sealed sets.

## 9. Functional requirements

Priority: M = must for v1, S = should, C = could.

### Data

| Id | Requirement | Priority |
|---|---|---|
| D-1 | A scripted oracle agent produces one trajectory per scenario by running CiteFlow's MCP tools | M |
| D-2 | Every trajectory passes the CiteFlow scorer before it is written to the training set | M |
| D-3 | Training and validation scenarios come from new seeds, new vendors and new invoice layouts; 1,500 to 3,000 trajectories over all 9 families, with extra injection, duplicate and bank-change cases | M |
| D-4 | A check proves no overlap between training data and the dev and sealed sets (scenario ids, seeds and content hashes) | M |
| D-5 | Data generation is deterministic from a seed and prints counts by family | M |
| D-6 | One family is under-sampled on purpose, to show whether gains follow sampling | S |

### Training

| Id | Requirement | Priority |
|---|---|---|
| T-1 | LoRA or QLoRA training of Qwen3-1.7B and Qwen3-4B on one 10 GB GPU | M |
| T-2 | Each run records base model revision, data hash, settings, library versions, seed, loss curve and duration | M |
| T-3 | Ablations on dev: training-set size 25%, 50%, 100%; with and without reason text | S |
| T-4 | Qwen3-8B QLoRA as a stretch run | C |

### Export and serving

| Id | Requirement | Priority |
|---|---|---|
| X-1 | Merge the adapter into the 16-bit base, convert to GGUF, quantize once to Q4_K_M | M |
| X-2 | An Ollama Modelfile whose chat template and tool-call format match Qwen3 | M |
| X-3 | A check that the served model returns a parsed tool call, run before any scoring | M |

### Evaluation

| Id | Requirement | Priority |
|---|---|---|
| E-1 | Baselines on dev: base 1.7B and 4B with prompt `agent-v1`, 3 passes each | M |
| E-2 | Fine-tuned models on dev with the same runner, scorer and prompt | M |
| E-3 | A fresh sealed set (about 100 scenarios, new seed, new invented business), made in a separate session and run once per model after training is frozen | M |
| E-4 | Sealed report with confidence intervals, per-family results and an error analysis | M |
| E-5 | General-ability regression check | S |

### Publishing

| Id | Requirement | Priority |
|---|---|---|
| P-1 | README case study and a model card for the adapter (as a document; the weights are not published) | M |
| P-2 | Pre-publish checklist passed before the repository goes public | M |

## 10. Risks

See `RAID.md`.

## 11. Open questions

None open at version 0.1. The repository name, the sealed-set scope and the publishing scope are decided in `DECISIONS.md` (D-001, D-002, D-003); the training stack in D-004.
