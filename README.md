# Qwen4 FP8 + Astra LoRA + DFlash2 on DGX Spark

A source-only recipe for serving a frozen FP8 Qwen4 checkpoint, teaching a separate
attention LoRA with validated Astra demonstrations, and connecting an isolated
Songe endpoint to an explicitly selected Hermes provider.

**Status:** the Astra GPU pilot and runtime tuning are complete. A native Songe
canary completed calibration and one optimisation step, then **rejected** its
candidate. Fresh inference recovery and a real Hermes tool task passed. Candidate
adoption and unattended-learning qualification remain unproven; keep automatic
dreams disabled. See [measured results and limitations](docs/live-validation.md).
No weights, teacher replies, credentials, private transcripts or raw experiment
logs are distributed. The serving script is a snapshot of the deployment entry
point, not a complete machine image.

```text
Hermes (explicit provider qwen4-astra-songe; existing defaults unchanged)
    | OpenAI-compatible chat / tool calls
    v
Songe NEW instance: 127.0.0.1:7614, $HOME/songe-qwen4
    | qualified upstream model qwen4-fp8-abliterated:astra-ft
    v
qwen4-fp8.service -> SGLang 127.0.0.1:8000
    | frozen pinned FP8 base + separate Astra seed/current LoRA
    | DFlash2 draft verification + gated-QKV allocation overlay
    v
DGX Spark unified memory

Songe learning path (one rejected GPU canary; distinct from Astra supervised NLL):
consented interactions -> synthetic practice -> response-only OPSD KL
 -> pause inference -> GPU train FROM seed/current adapter -> evaluate candidate
 -> adopt or reject -> restart inference + health + new-request check

Existing Inkling Songe 127.0.0.1:7613 and its history stay untouched.
```

## What is actually measured?

A 64-step rank-16 pilot improved content-correct answers on 32 synthetic heldout
cases from **16 to 29**, with three arithmetic failures remaining. Decode slowed
from **64.44 to 58.50 tok/s** and six real Hermes tasks took **58.14 to 67.33 s**;
both variants passed all six. This is not a broad quality or speed win. Each
variant separately retrieved three canaries from an actual 259,946-token input.
It is not proof of four full-context streams or bit-exact speculative parity.
See [benchmarks](docs/benchmarks.md) for conditions and the separate runtime run.

## Benchmark infographic

[![Qwen4 Astra and Songe: measured answer gains, slower decode, long-context retrieval and a rejected Songe update](assets/qwen4-astra-songe-benchmarks.png)](assets/qwen4-astra-songe-benchmarks.png)

[Accessible description, sources and artwork provenance](assets/infographic.md) ·
[Machine-readable snapshot](assets/infographic-data.json).
The graphic is a fixed snapshot of `e0e255c`, not a claim of loop GPU results.

## Start here

1. Read [operations and prerequisites](docs/operations.md) before changing a
   running inference service. A local training image ID is **not pullable**;
   historical build inputs were recovered but a portable rebuild is unverified. The launcher's memory-guard dependency
   must also be supplied explicitly. These are real reproducibility limits.
2. Use [training](docs/training.md) to understand collection, masking, cache
   preflight, GPU pilot, and serving metadata conversion.
3. Keep [Songe](docs/songe.md) disabled for automatic learning until its release
   gates are met; use [Hermes](docs/hermes.md) for opt-in routing only.
4. Run the dependency-free public tests:

   ```bash
   bash scripts/check.sh
   ```

CPU tests use explicitly fake teacher fixtures; they never call a model, download
weights, or import a GPU training framework. The separately supplied
`lora-overlay/test_geometry.py` requires the pinned SGLang environment and is not
silently counted as a portable CPU-suite pass.

## Optional research (not deployed)

[Recurrent-depth research and native FP8 GPU tests](docs/recurrent-depth.md) now
include a measured follow-up: the supplied T2/T3 bridges regressed on eight
non-thinking arithmetic cases and were not promoted. The no-cache reference port
is not a qualified SGLang/DFlash2 runtime or a 256K loop deployment.

[Sampling candidates](docs/sampling.md) compares a community proposal with the
model-card guidance and specifies controlled follow-up checks. No sampling change
or new GPU experiment is claimed by that research handoff.

## Pins and scope

| Component | Reference |
|---|---|
| Target | `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` |
| Target revision | `41c3a9479477acd87ee12abe0c6f113db1c97471` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` ([verified provenance](docs/draft-provenance.md); explicit licence still absent) |
| Serving image | `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` |
| Training environment | Transformers 5.26 native FP8 autograd + PEFT, `experts_implementation="grouped_mm"` |
| Local training image ID | `sha256:8c4b3e1da4014f50c215606b207f3a5025963e0ef78c8db1224248f09381732a` (local build; recovered historical Dockerfiles, rebuild unverified) |
| Installed Songe fork baseline | alpha15, `1183d42f0e4d817b5e5df4d4a2a47b4263fdf37e` ([source patch](songe/patches/qwen4-astra-alpha15.patch); one GPU canary rejected; adoption unproven) |

This is a Linux/NVIDIA Spark recipe; macOS can run the CPU suite but not the GPU
pipeline. Audit `trust_remote_code` dependencies, model licences, teacher terms
and tool execution privileges. An abliterated model is not an application safety
boundary. [Apache-2.0](LICENSE) covers this recipe, not third-party model assets;
see [NOTICE](NOTICE) and [security policy](SECURITY.md).
