# Native Songe canary: trained, gated, rejected

This is a measured integration milestone, **not a quality improvement or a fully
qualified unattended-learning release**. The immutable Astra seed remains selected.
No gate was bypassed and no synthetic candidate was promoted.

## Real GPU execution

The normal scheduler paused SGLang, ran native FP8 calibration, then ran one
labelled synthetic Deep Dream. Calibration completed 11 measurement rows through
sequence length 1024 (teacher sequence measured through 957). This is a training
window; it does not change or independently re-prove 262144-token serving.

The cycle recorded one optimiser iteration over two sampled training/rehearsal
examples, finite response-only OPSD loss **0.0008368101**, and a training-step
measurement of **6.61 seconds**. Load, calibration, evaluation and inference
restart are excluded from that step time. The worker recorded finite nonzero
adapter deltas on the ten targeted full-attention layers, with zero layer deltas
elsewhere. This is persisted worker evidence, not an independent recount of all
80 final adapter tensors or a retained finite-gradient audit.

The gate rejected scales 1.0 and 0.5. The held-out response was unchanged (tie),
and the per-scale reason was “Waiting for held-out experience”; the final reason
was “No adapter scale passed the real gate”. One held-out synthetic scene cannot
establish broad quality. The measured held-out KL was 0.00858544 before training,
0.01413682 at full scale and 0.01038311 at half scale. General KL was 0.03477284
and 0.03634582 respectively. These are internal gate diagnostics, not accuracy.

Rejection cleanup deleted candidate/checkpoint files. Therefore this run cannot
support an independent post-hoc candidate hash or tensor-by-tensor comparison.
Retain a private, consented evidence snapshot **before cleanup** in any follow-up
that needs that stronger proof. No candidate or private logs are distributed here.

## Operational failures retained

Earlier attempts exposed and led to fixes for:

- Served aliases being mistaken for local checkpoint paths.
- Artifact placement next to a read-only model across Docker mount boundaries.
- Memory attribution to the Docker client instead of the native worker PID.
- Planned train/serve transitions exhausting a conservative systemd start limit.
- Strict process-paging cancellation during loading despite substantial free RAM.

The last case was addressed without relaxing the generic memory guard: the worker
now has `--memory 105g --memory-swap 105g`. The actual cgroup read-back showed
`memory.max=112742891520`, `memory.swap.max=0`, and zero worker swap in use.
Host-wide swap remains enabled. GPU driver memory accounting is not completely
covered by a cgroup cap; host/device reserve and pressure checks remain necessary.
The cap is tailored to this Spark, not a universal hardware recommendation.

## Post-rejection recovery and Hermes tools

After the trainer exited and SGLang restarted, a **fresh** request through Songe
returned the exact requested recovery marker with 31 prompt and 6 completion
tokens. A separate real installed Hermes `AIAgent` test used the saved provider's
endpoint/model/extra-body settings, an isolated Hermes home, terminal/file tools,
and no model fallback. It read a newly generated random challenge, ran Python,
and wrote a SHA256-and-sum JSON artifact matching the independent parent result.
The trace includes actual read-file, terminal and read-back calls. End-to-end
harness time was 22.96 seconds, including isolated runtime preparation; the agent
reported 5,363 input, 275 output and 14,592 cache-read tokens. These categories
are reported separately rather than added as if they were unique prompt tokens.

A serial one-output-token likelihood probe compared the Songe alias with the
qualified Astra model and the raw FP8 base. Songe and qualified Astra returned
identical top-20 log probabilities; the raw base differed (14 shared entries,
maximum shared log-probability difference 14.24749). This supports correct seed
routing for that probe; it does not establish bit-exact speculative parity or
JSON quality. The probe's first output was a Markdown fence, not valid JSON.

## Not established

- Candidate adoption, served effect of a Songe-trained candidate, or undo after
  adoption; the observed candidate was rejected.
- Independently retained candidate tensor hashes or a finite-gradient audit.
- Every cancellation/timeout path or graceful shutdown: a prior proxy shutdown
  exceeded its stop timeout and was killed before recovery.
- Broad quality gains, reliable indefinite learning, or learning at 256K.
- A portable training-image rebuild or a reboot-proof transport setup.

Keep automatic dreams disabled until the remaining deployment gates are met.
Synthetic canary history belongs in an isolated test installation, not normal
user history. Operator recovery chats can trigger normal orphan-practice pruning
and remove synthetic scenes that have no real signals; use a fresh test root
or a separately reviewed fixture lifecycle, never fabricated user corrections.
