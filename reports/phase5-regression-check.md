# Phase 5 general-ability regression check

The 12 prompts are general questions written for this check, with no tools and no business data. Each frozen fine-tuned model (D-033) and its base model answered the same prompts once through Ollama with `python -m citetune.regression run MODEL...`: thinking off, temperature 0, seed 0, a 4,096-token context and at most 768 reply tokens, so the two answers differ only by the weights. The answers are in `reports/regression/<model>.json`. Nine prompts have one clear answer and a text check (every expected text in the answer, case-blind). All 48 answers were read in full and compared pair by pair, as TRD section 8 asks.

## Result

| Pair | Text checks, base | Text checks, fine-tuned | Read in full |
|---|---|---|---|
| Qwen3-4B: base 4B, q4-half-flag4 | 9/9 | 9/9 | No regression found |
| Qwen3-1.7B: base 1.7B, q17-half-flag4 | 8/9 | 6/9 | Two new errors and a weaker email |

### 4B

The fine-tuned 4B answers have the same content and quality as the base answers, and often almost the same words. It answered every checked prompt correctly. Small differences: its multiplication answer and its JSON object are shorter (the JSON has no code fence, which matches "return only a JSON object" better), and its palindrome function also removes spaces and punctuation. No answer contains a tool call, tool name or accounts-payable wording.

### 1.7B

- **word-problem:** the fine-tuned model added 2 hours and 35 minutes to 09:40 separately and then added the two times, which gives 21:55. The base model gave 12:15, which is correct.
- **list:** the fine-tuned model gave red, blue and yellow (the primary colours of paint) for the primary colours of light. The base model gave red, green and blue.
- **translate:** both models translated "chair" as "canapé" (sofa), so this error is not new.
- **email:** the fine-tuned email mixes up the roles. It says that the writer is already away, and it offers help to the neighbour instead of asking for it. The base email has no such error.
- The other 8 answers are correct for both, with the same content.

No answer contains a tool call, tool name or accounts-payable wording.

## Limits

- 12 prompts, one answer each, with greedy decoding. Two changed answers in the 1.7B pair are a sign, not a measured rate; another wording of the same prompts can give other results.
- The prompts test short general tasks only. They do not test long answers, other languages beyond one French sentence, or knowledge in depth.
- The base and fine-tuned models are the same GGUF Q4_K_M quantization, so the check shows the effect of the adapter, not of quantization.

## Answers

The full answers are in `reports/regression/<model>.json`. To see each pair side by side with the text checks ("pass", "FAIL", or "read" for a prompt with no check), run `python -m citetune.regression report citetune-base:4b citetune-q4-half-flag4:4b` (or the 1.7B pair).
