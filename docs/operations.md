# Setup, operation and rollback

## Prerequisites and boundaries

Use a Linux DGX Spark with a working NVIDIA container runtime, Docker, ample
unified RAM/disk, and a CUDA stack compatible with the pinned serving image.
No universal minimum-memory or concurrent full-context guarantee is made. Keep
both services on loopback; SSH to a host alias such as `dgx-spark`, not a
published private address. Avoid unauthenticated LAN exposure.

Before any change, record service state, current image/model revisions, adapter
hashes, runtime flags and a known-good response locally. Back up private Songe
data securely outside this repository. Review the source, model and teacher
licences. An upstream digest pin does not eliminate remote-code supply-chain
risk (`--trust-remote-code` is used). Never run the recipe with secrets in shell
tracing or command-line arguments.

## Layout and assets

The launcher uses environment variables; override all legacy layout defaults
explicitly. Example on the GPU host (source checkout at `$PWD`):

```bash
export QWEN4_HOME="$HOME/qwen4-runtime"
export SONGE_DATA_DIR="$HOME/songe-qwen4"
export ASTRA_ADAPTER_DIR="$HOME/qwen4-adapters/astra-seed"
export LORA_OVERLAY="$PWD/lora-overlay"
export MEM_FRACTION=0.62
mkdir -p "$QWEN4_HOME/models" "$QWEN4_HOME/sglang-cache" "$SONGE_DATA_DIR"
chmod 700 "$SONGE_DATA_DIR"
```

Populate `$QWEN4_HOME/models/qwen4-fp8-abliterated` with the target snapshot
`slugger2333/Qwen4-35B-A3B-FP8-Abliterated` at
`41c3a9479477acd87ee12abe0c6f113db1c97471`. Populate
`$QWEN4_HOME/models/dflash2` from `RadixArk/Qwen4-35B-A3B-Dflash2`.
Pin the draft to `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`; the deployment
verification matched all four downloaded files to the public pinned metadata.
See [draft provenance](draft-provenance.md) for exact hashes/sizes and the remaining
licence caveat. Use a supported Hugging Face downloader, preserve snapshot
symlink targets and any licence files. Do not rely on mutable latest revisions.
Place the validated seed serving adapter at `ASTRA_ADAPTER_DIR`; no adapter is
bundled. See training.md for generating one and for recovered training build inputs and remaining gaps. Keep seed and mutable current/candidate adapters in separate paths.

The serving image is a registry pullable immutable reference:

```bash
docker pull lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
```

The local **training** image ID is different and not pullable. Populate the
serving kernel/cache dependencies before the launcher sets HF_HUB_OFFLINE=1.
Treat caches as executable inputs and record their provenance.

### Deployment helper and credential prerequisites

`scripts/serve-qwen4.sh` is an unchanged deployment-script snapshot. It expects
an existing memory-guard helper at
`$QWEN4_HOME/recipe/launch/memguard.sh`. That helper is **not included** in the
source release because its licence review is pending. Recover and audit it, or deliberately provide a
locally reviewed compatible monitor before using the script. Do not install a
no-op guard or call a missing helper a working protection mechanism. The
launcher starts the guard asynchronously; a missing/exited guard will not
necessarily stop Docker. `scripts/preflight-serving.sh` therefore checks the
helper before launch, but file existence is not a proof of guard effectiveness.
This dependency remains a reproduction gap, not evidence of universal OOM safety.

The launcher reads a locally provisioned admin credential from
`$SONGE_DATA_DIR/upstream-admin-key`, exports it only by variable name to Docker,
and mounts Songe data read-only in the container. Provision a strong credential
with your local secret-management workflow, restrict the file to mode 600 and
the directory to mode 700, and never commit it. No literal/example key is
provided. Docker administrators can inspect container environment/mounts; the
read-only data mount is not a secrecy boundary from trusted host admins. Keep
unnecessary private files out of that directory.

## Start and verify, with systemd supervision

The intended inference unit is `qwen4-fp8.service`, listening at host
127.0.0.1:8000; the container binds internally to 0.0.0.0 but Docker publishes
loopback only. Preserve the existing unit and its environment file rather than
blindly replacing it. It should execute `bash /path/to/scripts/serve-qwen4.sh`
with the explicit environment above, use a dedicated operator account and
controlled restart behaviour, and remove a stale `qwen4-server` only after
confirming ownership. Use a same-user systemd unit; a neutral Songe `%h` template is linked in songe.md.

```bash
bash scripts/preflight-serving.sh
# After reviewing the existing unit and saving a rollback copy:
systemctl --user restart qwen4-fp8.service
systemctl --user is-active qwen4-fp8.service
curl --fail --max-time 10 http://127.0.0.1:8000/health
curl --fail --max-time 10 http://127.0.0.1:8000/v1/models
curl --fail --max-time 120 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-fp8-abliterated:astra-ft","messages":[{"role":"user","content":"Return READY only."}],"max_tokens":16,"temperature":0}'
```

If your local server requires client authentication, use your secret manager's
header/file support without shell tracing; do not place keys directly in argv.
Check actual response, native tools, resolved qualified adapter, GPU/host memory
and cold/warm request responsiveness, not just process state or `/v1/models`.
A bare `astra-ft` alias may route incorrectly; use the full qualified name.
Songe setup is not complete until the parent verifies the final learning patch.

## Shared-memory training transaction (required design)

Never leave inference loaded while training on this shared-RAM host. Before
training, acquire an exclusive ownership lock, stop admitting new work, drain
or cancel in-flight work with a deadline, and pause inference deliberately.
Remember the pre-operation service state. Only then load the frozen FP8 base
and seed/current adapter. Bound training wall time and child processes.

The controller must install cleanup **before** stopping inference: on success,
exception, timeout, cancellation and signal, stop/remove its own training
container, release GPU allocations, restore the prior inference state, wait for
health with a deadline, then send a genuinely new chat/tool request. A trap
alone cannot survive SIGKILL/host loss: systemd supervision/recovery fencing and
operator alerts are required. Never declare recovery on a stale cached reply.
Do not restart an unrelated stopped service or terminate another job's container.

Train to a candidate path; evaluate before adoption, reject failing arithmetic,
tools, latency or memory gates, and atomically switch only after checks. Keep
seed/current/previous state plus hashes transactionally consistent. The initial
and undo baselines must both retain Astra, not silently select raw FP8. The source implementation and exact bootstrap are documented in songe.md;
real automatic-learning GPU and recovery verification remains pending.

## Rollback

1. Pause new learning and stop only the NEW Songe instance on port 7614. Leave
   the existing Inkling Songe 7613 service/history alone.
2. Reject an unvalidated candidate. Restore the previous known-good adapter and
   routing, or the immutable Astra seed if no previous candidate exists.
   Confirm `qwen4-fp8-abliterated:astra-ft` still resolves to that seed. An undo
   action must not disable LoRA and fall through to the raw base.
3. Restore the saved serving script/unit/environment/image pin if a runtime
   change caused failure, restart inference, verify health and a fresh qualified
   request. Keep rejected candidates and diagnostics private for investigation.
4. Remove only the opt-in Hermes provider if desired; check that `model.default`
   and `fallback_providers` exactly match their pre-change values.

The raw base can be used as an explicitly labelled diagnostic comparison, not
as an unannounced initial/undo learning baseline. Container restart policies,
memory monitoring and request limits are operational guardrails, not guarantees.
