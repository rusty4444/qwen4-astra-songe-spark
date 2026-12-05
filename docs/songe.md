# Songe integration: pending final GPU validation

**Release gate: PENDING parent final verified patch/config.** No automatic-learning
configuration, training command hook or success result is invented here. The
separate worker owns implementation; its source tree is not vendored or modified
by this recipe. Installed baseline: Songe alpha15 fork commit
`1183d42f0e4d817b5e5df4d4a2a47b4263fdf37e`. That commit is not a claim about the
final Qwen4 learning patch. Songe upstream is Apache-2.0; any derived overlay
added here must retain upstream notices, mark modifications and include LICENSE.

## Instance isolation and serving contract

Use a NEW instance with data `${HOME}/songe-qwen4` and listen only on
127.0.0.1:7614. Preserve the old Inkling Songe on 7613 and its history, state,
ports and services. Do not copy old credentials, private training data or a
model-specific adapter into this instance. Back up private state separately.

The upstream OpenAI-compatible inference endpoint is
`http://127.0.0.1:8000/v1`, operated by `qwen4-fp8.service`.
The upstream model must be **`qwen4-fp8-abliterated:astra-ft`**, not bare
`astra-ft`, and not raw `qwen4-fp8-abliterated`. Initial state and undo/reset
baseline retain Astra seed weights. The immutable seed path and mutable
current/candidate/previous paths need separate ownership and bookkeeping.
`max-loaded-loras=3` is a serving limit, not evidence that arbitrary adapter
stacking or concurrent learning works. The serving snapshot uses one LoRA per
batch; continuation should preserve learning in one seed-derived adapter rather
than assuming SGLang composes multiple LoRAs.

## Automatic GPU learning acceptance contract

The implementation must demonstrate all of the following before use:

- Explicit consent/data policy, secrets/private text exclusion, retention bounds,
  source provenance, and a separate independent evaluation holdout.
- Load seed/current adapter **as trainable**, not create a fresh zero adapter;
  keep original FP8 model frozen and unmerged. Match rank/target geometry.
- Use Transformers 5.26 + PEFT with `experts_implementation="grouped_mm"` for the
  native FP8 autograd path; pin/record the complete actual training environment.
- Preserve native control-token/chat-template prefix, assistant-only labels,
  real assistant tool-call targets and exact prefix checks. Mask system/user/tool
  context; refuse missing targets/prefix mismatch rather than train full text.
- Exclusive job ownership; pause inference to fit shared RAM; finite gradients,
  bounded runtime; cleanup/restart on failure/cancel; watchdog for lost workers.
- Verify new-request responsiveness after recovery and prove old 7613 history
  unchanged. Health-only and stale replies are insufficient.
- Evaluate a candidate against its starting seed/current adapter before adoption;
  include arithmetic, tools, quality, latency and memory gates. No unconditional
  auto-adopt on decreasing training loss. Save auditable local receipts/hashes.
- Undo restores the last known-good seed-derived state; first undo goes to Astra
  seed, never raw model. Survive restart without losing that baseline.

## Parent completion checklist before publishing as operational

Supply the final public patch/commit and its upstream provenance; actual supported
configuration keys and sanitised example; full portable training build provenance
or an explicit remaining blocker; dry-run and **real GPU** train/evaluate/adopt
and reject/undo receipts; bounded failure/timeout/cancellation restoration tests;
new-request/health checks; qualified routing checks; verification that learning
starts from seed/current and FP8 stays frozen; independent readback that old
Inkling and Hermes default/fallback routing are unchanged. Replace this pending
section only with measured outcomes, including failures and limitations.

Until then this repository documents a measured offline Astra pilot plus an
intended Songe architecture, not a completed self-improving deployment.
