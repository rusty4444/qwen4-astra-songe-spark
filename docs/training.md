# Training methodology and reproducibility

## What the pilot trains

The target checkpoint remains FP8 and frozen. No merge, NVFP4 conversion,
expert tuning, vision tuning or n-gram tuning is performed. `train_lora.py`
selects 40 full-attention Q/K/V/O projections with a regex and asserts that only
attention LoRA parameters require gradients. Rank 16, alpha 16, dropout 0,
3,440,640 trainable parameters, 64 optimiser steps, accumulation 4, maximum
sequence length 1024, seed 3407, AdamW initial LR 1e-4 decaying linearly to zero,
gradient clipping 1.0 and non-reentrant checkpointing define this pilot.

This script intentionally creates an initial seed from a zero-initialised LoRA.
It is **not** the Songe continuation trainer. Running it on new interactions
would reset learning. Songe must instead load the existing Astra seed/current
adapter as trainable and preserve the original frozen FP8 checkpoint.

## Data and legitimate teacher access

`corpus.py` deterministically constructs 160 invented examples across JSON,
decimal arithmetic, read-only tool choice and pure Python transformation. There
are ten template families per category, four variants per family. Families 0–7
train (128 cases); families 8–9 are held out (32 cases). IDs, prompts and families
are disjoint, but all cases still share a small synthetic generator. This is
not independent natural-distribution testing.

Before collection, check applicable third-party teacher/subscription terms for
training, distillation, retention, output reuse and redistribution. Possession of
CLI access is not permission to reuse output for every purpose. No teacher
corpus or adapter is licensed for redistribution by this source release.

The collector uses normal authorised `codex exec -m gpt-6-astra`, ignoring user
config, ephemeral sessions, read-only sandbox and approval policy never. The
prompt disables tools and the event allowlist rejects any execution/tool item
or unknown event. This is fail-closed validation, not a claim that a prompt
alone technically disables every CLI capability. Use an otherwise empty
working directory; do not expose private files. No authentication bypass,
credential copying, quota rotation or fallback teacher is implemented.

```bash
# Run only after checking teacher terms and authenticating normally outside Git.
mkdir -p .local/teacher-work .local/run/teacher
python3 training/collect_teacher.py --root "$PWD/.local/teacher-work" \
  --out "$PWD/.local/run/teacher"
```

Collection batches 8 examples, admits at most one repair, retains progress and
hashes evidence for resume. Auth/quota/capacity/missing-CLI failures stop without
automatic repair. An interrupted attempt/lock requires manual review rather than
an ambiguous paid replay. Oracle answers/tests are never included in public
teacher prompts. Exact JSON, decimal values, function selection/arguments, and
bounded Python execution decide acceptance, not schema conformance alone.
The AST whitelist/subprocess resource limits are defence in depth, **not a
hardened sandbox for hostile code**; do not run untrusted internet code here.

## Native labels and offline preflight

GPU scripts use container paths `/work` and `/models/target`; mount a dedicated
run directory and the pinned model read-only. Source files are mounted separately
at `/recipe/training`. The data preparer reads `/work/teacher/accepted.jsonl`.
It checks 160 unique rows and the 128/32 split, uses the target tokenizer's
native chat template with `enable_thinking=False`, and computes a generation
prefix for all preceding messages including tool schemas/control tokens.
`assistant_labels` requires exact token-prefix equality and nonempty assistant
targets. System, user and tool context labels are -100; native assistant tool
call targets are supervised. Never replace this with string-length masking or
full-input labels.

Populate and audit the model/tokenizer/kernel caches in an explicit networked
preparation step before going offline. Required cached kernel major versions:
fla 3, mamba-ssm 7, finegrained-fp8 4, activation 2, einops 1. The preflight
resolves local-only commits and rejects missing/empty snapshots, broken links
and links escaping HF_HOME. It does not prove GPU kernel compatibility.

## Recovered build provenance — not a reproduced build

The historical training image ID is
`sha256:8c4b3e1da4014f50c215606b207f3a5025963e0ef78c8db1224248f09381732a`.
It is a **local Docker image ID, not a registry tag or pull digest**.
Do not run `docker pull` on it. Two actual historical inputs were recovered:

- [`training.Dockerfile`](../training/build-provenance/training.Dockerfile)
  starts from the pinned SGLang digest, copies a local SpecForge checkout and
  installs it without dependencies, then installs Transformers 5.26.0 plus
  several unpinned packages and a bounded liger-kernel range.
- [`training-template.Dockerfile`](../training/build-provenance/training-template.Dockerfile)
  extends a local intermediate tag and appends `qwen4-template-addon.py` to
  SpecForge's template module. That addon's source and the exact SpecForge
  checkout/build context are **not supplied** here.
- [`observed-packages.txt`](../training/build-provenance/observed-packages.txt)
  records the actual reported runtime: Torch 2.14.1+cu130, Transformers 5.26.0,
  PEFT 0.18.1, Accelerate 1.16.0, kernels 0.19.1, SafeTensors 0.8.0,
  huggingface-hub 2.5.0 and tokenizers 0.23.3. This is an inventory, not a complete
  dependency lock or a guarantee that the recovered Dockerfiles recreate it.

The historical build sequence is structurally `docker build -f
training.Dockerfile -t qwen4-dspine-training:before-qwen4-template .` followed by
`docker build -f training-template.Dockerfile -t YOUR_LOCAL_TRAINING_TAG .` in the
original build context. These commands have **not** been newly executed and the
required context is incomplete in this release. Do not present these Dockerfiles
as a tested standalone build, or infer the exact final image hash from them.

Remaining build gaps: SpecForge commit/context, template addon, complete locks,
CUDA/architecture compatibility and offline kernel cache commit inventory.
Recover and audit these inputs, rebuild separately and validate before claiming
reproduction. Songe's current worker contract hard-pins the historical local
image ID; a new image requires an explicit reviewed pin update and new GPU proof,
not a silent substitution. The FP8 production snapshot must remain immutable.

If you already possess the local image, verify it with `docker image inspect`.
The following commands require an **existing, independently validated** image
reference and prepared cache; they do not solve the remaining build gaps:

```bash
: "${TRAIN_IMAGE:?set to your locally available validated training image}"
: "${MODEL_DIR:?pinned target snapshot}" "${HF_CACHE:?prepared cache}"
RECIPE_DIR=$PWD
RUN_DIR=$PWD/.local/run
# Inference must be paused first; see operations.md. Do not run concurrently.
docker run --rm --gpus all --ipc=host --network none \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/cache \
  -v "$HF_CACHE:/cache:ro" -v "$MODEL_DIR:/models/target:ro" \
  -v "$RECIPE_DIR/training:/recipe/training:ro" -v "$RUN_DIR:/work" \
  --entrypoint bash "$TRAIN_IMAGE" -euc '
    python /recipe/training/preflight_kernel_cache.py
    python /recipe/training/prepare_native_data.py
    python /recipe/training/train_lora.py --steps 64
    python /recipe/training/prepare_serving_adapter.py
  '
```

Some caches/kernels may need a separate writable compile cache; identify and
prepare that in your validated image rather than making the model writable or
silently enabling network access. The scripts write only run outputs. Runtime
GPU execution and image build were not repeated by public CPU CI.

## Evidence and serving export

The trainer checks finite losses/gradients, FP8 parameter presence, frozen-base
versus zero-adapter agreement within measured repeat noise, nonzero adapter
changes, and an adapted logit effect above noise. It saves assistant-only NLL,
checkpoint hashes and timing in a local receipt. The pilot changed all 80
adapter tensors. NLL is mean per-example loss, not an independently token-weighted
corpus perplexity or broad accuracy metric.

`prepare_serving_adapter.py` is pilot-specific: it requires a 64-step Astra
receipt and exactly 80 tensors/40 nonzero B projections. It converts the regex
to explicit q_proj/k_proj/v_proj/o_proj leaves and layers 3,7,…,39, verifies PEFT
meta-model shapes, and checks identical weight hashes. It does not retrain or
merge tensors. Do not reuse these pilot assertions for arbitrary Songe adapters.

The SGLang gated-QKV overlay allocates 9216 rather than 5120 rows for this model
(query plus output gate plus K/V). It patches both utility and pool aliases,
checks the expected old dimensions, and fails interpreter startup on an
unexpected patch error. It is tied to the pinned single-Spark serving image;
not a generic tensor-parallel fix. Test it separately in that environment with
`PYTHONPATH` **unset** on startup:

```bash
# Inside the pinned SGLang environment with this repo at /recipe:
cd /recipe/lora-overlay
# A clean normal interpreter, without startup overlay in PYTHONPATH:
env -u PYTHONPATH python test_geometry.py
```

The test deliberately checks original RED geometry before calling install;
preloading sitecustomize defeats that assertion. The portable suite instead
uses labelled fake SGLang interfaces to exercise guard/idempotency behaviour.
Before adoption, test qualified adapter routing, heldout content, native/served
likelihood within cross-engine tolerances, latency, real tool execution and
long-context retrieval. Reject regressions rather than adopting on NLL alone.
