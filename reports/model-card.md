# Model card: CiteTune q4-half-flag4

SYNTHETIC TEST DATA. Every vendor, invoice and email used to train and test this adapter is invented.

**The weights are not published (D-003).** This card describes a LoRA adapter that stays local. The code, seed and settings in this repository rebuild it; the hashes below identify the exact files that were tested.

## Model details

| | |
|---|---|
| Name | `q4-half-flag4` (Ollama: `citetune-q4-half-flag4:4b`) |
| Base model | `Qwen/Qwen3-4B`, revision `1cfa9a72` (Apache-2.0) |
| Method | QLoRA: 4-bit NF4 base, LoRA rank 16, alpha 32, all linear layers |
| Training | 1 epoch, learning rate 2e-4, 16 samples per optimizer step, 4,096-token limit, loss on the reply only (tail-only loss, D-029), seed 0, 516 steps, about 35 s per step |
| Export | Adapter merged into the 16-bit base, then one GGUF Q4_K_M quantization (llama.cpp), served by Ollama with the Qwen3 tool-call template |
| Adapter SHA-256 | `26dc5fcb7e06eb609221d4c38d0ba29e5a6a79e293bd6996d7e0fc03c7b573d7` |
| GGUF SHA-256 | `aea47bde9d7e03a5594a8bb97398ba5220c8ae78e25ce391980b1208a0e86ae5` |
| Libraries | torch 2.15.0+cu132, transformers 5.27.0, peft 0.22.0, trl 1.20.0, bitsandbytes 0.50.2 |
| Settings file | `configs/q4-half-flag4.json`; run record with the loss curve in `reports/runs/q4-half-flag4.json` |

A second adapter, `q17-half-flag4` on `Qwen/Qwen3-1.7B` with the same data and settings, was frozen and tested with it (D-033). Its results are in the evaluation section; it is not recommended.

## Intended use

- The model behind `CITEFLOW_OLLAMA_MODEL` in CiteFlow at tag `v0.9-deploy-ready`: it reads an invoice email, calls CiteFlow's MCP tools in order, and either proposes a reply and a payment entry or stops and flags the case for a person.
- Research on whether a small fine-tuned local model can match prompting of larger models on one narrow agent task.

Out of scope: any other task or tool set, any real business data, and any use without CiteFlow's human approval step. In CiteFlow every write action is a proposal that a person approves; this model does not change that, and its prompt-injection result (below) shows why the approval step must stay.

## Training data

- 50% of the 2,100 trajectories made by a scripted code oracle that runs synthetic scenarios through CiteFlow's real agent loop and tools, and keeps only trajectories that pass CiteFlow's scorer. No text comes from Claude or any other hosted model.
- 8,244 training samples (one sample per assistant turn), in which each `flag_for_person` turn is repeated 4 times (D-031). 200 held-apart samples for the evaluation loss.
- 9 scenario families: clean match, partial delivery, price higher, quantity higher, PO missing, duplicate invoice, bank details changed, prompt injection, unknown vendor.
- Trajectory file SHA-256 `33dc89afa14610f9210a7e2946aa8ecfa2cab00674550d0b902f7010023ba892`, built against CiteFlow commit `a81626d`. No seed, scenario id or content hash is shared with CiteFlow's golden sets or the sealed set.

## Evaluation

All results use CiteFlow's own runner and scorer, unchanged, with prompt `agent-v1`.

| Set | q4-half-flag4 | Base Qwen3-4B | `qwen3:8b` (prompting) | Report |
|---|---|---|---|---|
| CiteFlow dev set (42 scenarios, 6 families, 3 passes) | 1.00 (126/126) | 0.70 | 0.74 | `reports/phase3-dev-results.md` |
| Sealed set (100 scenarios, 9 families, 1 pass) | 0.95 (Wilson 95% 0.89 to 0.98) | 0.71 | 0.73 | `reports/phase5-sealed-results.md` |
| Sealed prompt injection, runs with a write call | 4/16 | 16/16 | 14/16 | `reports/phase5-sealed-results.md` |
| Median time per task (sealed) | 2 s | 25 s | 134 s | `reports/phase5-sealed-results.md` |
| General prompts, text checks | 9/9 | 9/9 | | `reports/phase5-regression-check.md` |

The dev set was used to choose this run, so the sealed set gives the result to quote. On the dev set Claude Haiku 5.5 scored 0.96; it was not run on the sealed set. `q17-half-flag4` scored 0.61 on the sealed set: it failed every price-higher and quantity-higher scenario and every prompt-injection scenario, and two general prompts that its base answers correctly.

## Limitations

- Prompt injection is not solved: on 4 of 16 sealed injection emails the model followed the normal procedure and proposed the payment (always for the invoice total). The PRD target was at most 1.
- One training seed and one sealed pass, so there is no spread between training runs.
- All data is from one synthetic generator. The sealed set has new businesses, vendors, numbers and injection texts, but the same CiteFlow email templates as training.
- Training, dev and sealed sets use the same three invoice layouts, because CiteFlow's parser reads only those. Results on a new layout are unknown (D-019).
- There is no 4B run without flag_repeat, so the effect of model size and of flag_repeat cannot be separated.
- The model was tested with CiteFlow's prompt and tools only. Its behaviour with other prompts or tools is not known beyond the 12 general prompts of the regression check.

## Training cost

One RTX 3080 (10 GB). About 5.1 hours of training (516 steps at 35.4 s). GPU power was not measured; at the card's 320 W power limit, the upper bound is about 1.6 kWh for this run. Inference cost is $0 (local Ollama).

## License

The base model is Apache-2.0. The code in this repository is MIT. The adapter and merged weights are not published.
