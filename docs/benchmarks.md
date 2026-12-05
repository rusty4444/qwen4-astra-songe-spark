# Recorded measurements, not a new benchmark run

These tables are curated from the completed Astra pilot report, training receipt,
evaluation summary and parent recount, plus the separate runtime-tuning report
and receipt. Raw responses, logs, private tasks and credentials are deliberately
not distributed. Public CPU CI does not reproduce these GPU measurements. The
parent recount regraded persisted real replies and hashes; it did not run new
inference. Earlier invalid bare-alias and undersized gated-QKV comparisons are
not evidence for the tables below.

## Astra pilot: base versus separate taught adapter

| Measure | Base | Astra LoRA |
|---|---:|---:|
| Content-correct heldout | 16/32 | 29/32 |
| Strict-format-and-correct | 8/32 | 29/32 |
| JSON content | 8/8 | 8/8 |
| JSON strict | 0/8 | 8/8 |
| Arithmetic | 4/8 | 5/8 |
| Tool choice and arguments | 4/8 | 8/8 |
| Python execution cases | 0/8 | 8/8 |
| Assistant-only mean example NLL | 0.278316 | 0.060858 |
| Median decode (12 requests each) | 64.44 tok/s | 58.50 tok/s |
| Median TTFT | 0.1502 s | 0.1486 s |
| Real Hermes tasks | 6/6 | 6/6 |
| Hermes total elapsed | 58.14 s | 67.33 s |
| Actual long input | 259,946 tokens | 259,946 tokens |
| Three retrieval canaries | 3/3 | 3/3 |

Decode change -9.21%; agent elapsed change +15.81% (slower); NLL reduction
78.13%. The 64-step rank-16/alpha-16 run used 128 train/32 heldout examples and
3,440,640 trainable parameters; all 80 tensors changed. Three arithmetic answers
still failed. JSON content fidelity did not improve, only its strict formatting.

Same isolated serving process/flags, adapter prewarmed, heldout before API
requests, sequential base then adapted, no flush between variants: not a
cold-cache or randomised/interleaved comparison. Qualified routing and matching
native/served assistant-likelihood effects were checked on eight JSON records,
not every category, using cross-engine tolerance, not bit-exact equality.

The original pilot restored base-only serving and left the adapter unpromoted.
The new seed-enabled launcher belongs to a subsequent integration stage; do not
rewrite the pilot receipt as evidence of automatic Songe adoption.

## Separate runtime-only tuning: original versus applied

| Measure | Original | Applied |
|---|---:|---:|
| Median serial decode, 12 requests | 66.6902 tok/s | 66.4239 tok/s |
| Real Hermes tasks | 6/6 | 6/6 |
| Hermes total elapsed | 55.6676 s | 53.4348 s |
| Cold-prefix elapsed | 9.8265 s | 10.3158 s |
| Warm-prefix elapsed | 0.2372 s | 0.2341 s |
| Near-limit retrieval | pass | pass |

Applied: context 262144; static memory 0.62; ReplaySSM speculative path;
resident PLE embeddings; BF16 KV; checkpoint interval 1024; cache reporting;
SM121 architecture hints; decode graph batch 4. The prior 0.60 static memory
layout did not admit the near-limit request with these changes.

Decode -0.40% is effectively flat; agent elapsed -4.01%; cold-prefix elapsed
+4.98%. Radix prefix caching was **already enabled**: this is not a new 40x
cache speedup. Applied warm request reported 42,048 cached tokens. Minimum
sampled host MemAvailable was 31.09 GiB across 38 samples, not an OOM guarantee.
The original baseline was reused from an identical-profile run with exact
profile-hash verification, not freshly interleaved. One suite per profile and
small differences do not establish significance. These numbers must not be
mixed with the Astra comparison to claim a combined throughput improvement.

## Limits and a better next evaluation

A shared synthetic generator with heldout families is a useful regression test,
not a measure of broad reasoning, safety, coding quality or real-user retention.
Long-context probes show actual input admission and three-canary retrieval,
not whole-context reasoning, bit-exact draft parity, or four simultaneous
full-context streams. Four is a request limit, not a capacity promise.

Before a release/adoption, randomise run order across repeated trials, report
variance and hardware/software/cache conditions, include independently authored
holdouts, real tool-call workloads, arithmetic regressions and long-context
retrieval, and measure TTFT/throughput/memory under realistic concurrency. Songe
learning must be separately measured against its starting seed/current adapter,
not silently against a weaker raw-model baseline. The subsequent native Songe
canary trained and rejected its candidate; [live validation](live-validation.md)
records that result and post-rejection recovery, not candidate-adoption proof.
