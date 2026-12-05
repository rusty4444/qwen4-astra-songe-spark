# Sampling candidates — queued, not applied

Source proposal: https://x.com/AestherML/status/2128949047369298409

This is a sanitised research handoff, not a newly reproduced sampler experiment.
No serving settings were changed for this review. Songe GPU-learning acceptance
and the separate runtime-loop experiment remain pending.

## Proposal versus model guidance

The post proposes temperature 0.6–1.0, top_p 0.95, top_k 20 and min_p
0.05–0.15, with a categorical warning against min_p=0. Its screenshot shows
temperature 0.60, top_p 0.95, min_p 0.15, repetition penalty 1.00, DRY 1 and
Draft Tokens Auto. The screenshot does not show a Top K value: 20 comes from the
post text. Toggle states must not be inferred from those values.

The [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README.md)
listed these recommendations when the handoff was prepared:

| Mode | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---:|---:|---:|---:|---:|---:|
| Thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

The post's categorical min_p warning is therefore **not the official
recommendation**. It is an empirical candidate, not an established defect.
The linked moving model card is a research reference, not an immutable recipe pin.

The deployment handoff reports the pinned FP8 generation configuration as
temperature=1.0, top_k=20, top_p=0.95, with min_p unspecified. The opt-in Hermes
provider disabled thinking but did not explicitly set these four sampler fields.
Neither observation proves effective request sampling: Hermes request construction
and Songe can supply overrides. Capture effective outgoing requests before
attributing behaviour to server defaults.

## Controlled follow-up

Keep the exact FP8 checkpoint, Astra adapter, prompts, output limits and reasoning
mode fixed. Preserve prior temperature-zero measurements as deterministic
controls, not as recommended user-facing sampling.

1. Record effective request parameters end-to-end, including whether top_p,
   top_k and min_p survive Songe forwarding.
2. Compare the effective current profile with the official non-thinking profile
   and the post's temperature/top_p/top_k/min_p profile of 0.6/0.95/20/0.15.
3. Isolate min_p at 0, 0.05, 0.10 and 0.15 with fixed temperature/top_p/top_k and
   repeated fixed seed sets. These are not guaranteed improvements.
4. Assess presence_penalty separately; changing it with min_p is not a
   single-factor experiment.
5. Score heldout answer fidelity, strict JSON, tool-call names/arguments, actual
   Hermes tool completion, repetition, output tokens, end-to-end latency and
   DFlash acceptance/throughput. Preserve paired regressions.
6. Verify that the [pinned DFlash2 implementation](draft-provenance.md) supports
   the requested stochastic filters. HTTP acceptance alone is not semantic
   proof. Include a raw-decoding reference; do not assert bit-exact speculative
   parity.
7. DRY is an additional sampler and Draft Tokens Auto is UI/engine-specific, not
   a portable SGLang or OpenAI request field. Do not copy either blindly.
8. Only then select explicit sampling for this opt-in provider. Never modify
   global Hermes defaults/fallback routing, and do not change Songe's OPSD
   training distribution simultaneously with inference sampling.

Run any GPU follow-up serially after the current Songe acceptance work. This
publication refresh ran only offline source/CPU checks, not these experiments.
