# Songe source patch and isolated setup

**Native canary result: trained and rejected.** Calibration, one optimisation
step, gate rejection, fresh inference recovery and an installed Hermes tool task
were exercised. Candidate adoption and unattended-learning qualification remain
unproven. Keep automatic dreams disabled. See [results and remaining gaps](live-validation.md).

## Source, licence and patch provenance

Upstream is [Sous Labs Songe](https://github.com/sous-labs/songe), recovered from
its README and `pyproject.toml` project URLs. Songe is Apache-2.0; retain its
LICENSE and notices when applying or redistributing modifications.

[`qwen4-astra-alpha15.patch`](../songe/patches/qwen4-astra-alpha15.patch) contains
22 code/test/project files against the **actual official upstream alpha15 commit
`1183d42f0e4d817b5e5df4d4a2a47b4263fdf37e`**. Checkout, `git apply --check`,
application and all 22 result hashes were verified using a clean export of that
exact commit. All 222 files under `src`, `tests` and `pyproject.toml` match the
reviewed final source, except the documented public sanitisation/notices.

The installed source import `3a1812d` was NOT a pristine upstream tree: it already
contained seven Inkling/vLLM/SGLang interoperability files. The first recipe patch
omitted those prerequisite changes and did not apply to official upstream. This
revision replaces it with a complete diff, including the helper and regression
tests, rather than just changing contexts. See [exact baseline delta](../songe/baseline-delta.md).
The measured implementation is `4021752` (full source pin
`4021752320a84068f10cca8b4cb3efbcff58c258`); the short identifiers are
local provenance, **not upstream commits to fetch**. No raw private Git history
is distributed.

The public diff excludes `.gitignore` and private deployment documentation,
changes personal example/test home paths to `/home/operator`, and adds explicit
modification/Apache-2.0 notices. It removes the private document from the sdist
include list. The patch includes both the pre-existing interoperability delta
and subsequent Qwen4 implementation, preserving the reviewed final source.
[`patched-files.sha256`](../songe/patched-files.sha256) identifies public results.

## Install the reviewed source, not a moving package

On the Linux GPU host with Python 3.11 or later, Docker permissions and a
reviewed inference **user** unit:

```bash
RECIPE_DIR=$PWD
export SONGE_SOURCE="$HOME/songe-qwen4-src"
git clone https://github.com/sous-labs/songe.git "$SONGE_SOURCE"
git -C "$SONGE_SOURCE" checkout --detach 1183d42f0e4d817b5e5df4d4a2a47b4263fdf37e
# If the object is unavailable or this check fails, STOP. Do not try latest,
# use --reject, or silently substitute a moving upstream revision.
git -C "$SONGE_SOURCE" apply --check "$RECIPE_DIR/songe/patches/qwen4-astra-alpha15.patch"
git -C "$SONGE_SOURCE" apply "$RECIPE_DIR/songe/patches/qwen4-astra-alpha15.patch"
(cd "$SONGE_SOURCE" && shasum -a 256 -c "$RECIPE_DIR/songe/patched-files.sha256")
python3 -m venv "$HOME/songe-qwen4-runtime"
"$HOME/songe-qwen4-runtime/bin/python" -m pip install "$SONGE_SOURCE[qwen4-host]"
```

`qwen4-host` adds **safetensors==0.8.0** for metadata-only validation using
`safe_open(..., framework="np")` and slice shapes. No host Torch is required.
Do not install the generic `torch`/`cuda` extra as a substitute for the pinned
training image: its dependency ranges differ from the measured GPU environment.
Do not run generic `songe init`/`doctor`/automatic upgrade over this patched runtime.

The training worker uses the patched `SONGE_SOURCE/src` read-only at its identical
absolute host path. Preserve it while jobs run; pip's installed host copy alone
is insufficient. The hard-coded local training image ID must already exist:
see [build provenance and remaining gaps](training.md). Source patch application
and CPU tests do not make this image pullable or newly reproduced.

## Bootstrap a NEW data root

The exact Astra seed is required: SafeTensor SHA256
`ec8cbefe9c9d85b659fd04ab71545f000a20971cbceaee93b7d1268291339e33`.
It is not distributed. A newly trained adapter will generally have another hash;
this patch intentionally rejects it without a separately reviewed contract change.

The model path must resolve to the approved Hugging Face
`snapshots/41c3a9479477acd87ee12abe0c6f113db1c97471` directory, not a renamed model
folder. Keep the base, source, seed, private data and optional dependency roots
separate; writable mounts overlapping protected inputs are refused.

```bash
export SONGE_DATA_DIR="$HOME/songe-qwen4"
: "${MODEL_SNAPSHOT:?set to the approved resolved HF snapshot}"
: "${ASTRA_ADAPTER_DIR:?set to the approved immutable Astra seed}"
PYTHON="$HOME/songe-qwen4-runtime/bin/python"
umask 077
# Data root must be absent or empty. Provision the admin key only AFTER bootstrap.
"$PYTHON" -m songe.models.qwen4_bootstrap \
  --data-dir "$SONGE_DATA_DIR" --model "$MODEL_SNAPSHOT" \
  --source-dir "$SONGE_SOURCE" --seed-adapter "$ASTRA_ADAPTER_DIR" \
  --upstream-url http://127.0.0.1:8000/v1 \
  --base-identifier qwen4-fp8-abliterated \
  --inference-service qwen4-fp8.service
# Registry default is automatic dreams ON: disable before first service start.
"$PYTHON" -m songe --data-dir "$SONGE_DATA_DIR" models qwen4-fp8-abliterated off
```

Bootstrap leaves trainability **pending**; do not edit calibration/support flags
to force eligibility. It writes initial metadata `kind="base"` intentionally.
At runtime `seed_version` maps that initial/undo version to the Astra PEFT seed;
SGLang routing is **`qwen4-fp8-abliterated:astra-ft`**, never bare `astra-ft` or
raw FP8. Learned versions restore their incumbent training adapter before teacher
snapshotting, including rebuilds. Serving context 262144 is distinct from the
initial training window 1024 and response budget 128.

`qwen4_options` is persisted per learner: approved base repository/revision,
`trust_checkpoint_code=true`, `enable_thinking=false`, seed path/alias, source
path, data path, inference service and `artifact_dirs=[]`. Optional
`runtime_deps_dir` supplies separately reviewed ordinary Linux Python worker
dependencies read-only; Torch/Transformers/PEFT/Triton/SafeTensors there are refused
to prevent shadowing the image. Seed approved offline kernel caches in
`$SONGE_DATA_DIR/runtime-cache/huggingface`; Inductor/Triton caches are separate
siblings. Inspect actual worker imports before loading weights.

Provision `upstream-admin-key` privately after bootstrap (directory 700, file
600); see [operations](operations.md). Mount the whole Songe data root read-only
in SGLang at the identical absolute host path for dynamic adapter discovery.
The Docker trainer masks the credential file and does not inherit its value.

## User service

[`songe-qwen4.service`](../songe/songe-qwen4.service) is a neutral `%h` template.
Review paths and install it as `~/.config/systemd/user/songe-qwen4.service`.
Both it and `qwen4-fp8.service` must belong to the **same user manager**: the patch
calls `systemctl --user show/stop/start` with argv lists, never sudo or a shell.
No system-wide polkit rule is needed for that same-user control.

```bash
mkdir -p "$HOME/.config/systemd/user"
cp songe/songe-qwen4.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now songe-qwen4.service
systemctl --user is-active songe-qwen4.service
curl --fail --max-time 10 http://127.0.0.1:7614/v1/models
```

The inference unit must actually stop its container and release GPU allocations.
User lingering, if desired, is an administrator-managed host policy; enabling a
unit does not itself guarantee operation after logout/reboot. Old Songe 7613,
its database, and Hermes default/fallback routing remain outside this recipe.

## Objective and GPU release gates

**Songe OPSD response-only native-token KL is NOT Astra supervised NLL.** Songe
samples assistant continuations for a student conditioned on a practice scene
and a teacher additionally conditioned on a lesson. Context/schema tokens are
conditioning, not loss targets. Native assistant/tool-call output tokens receive
KL supervision. It does not run `training/train_lora.py` or train directly on
recorded conversations. Quick Dream changes prompt lessons, not weights.

The FP8 production base is immutable/read-only and unmerged. Only the rank16,
alpha16 full-attention q/k/v/o LoRA (80 tensors, 3,440,640 parameters) is trainable.
The scheduler parks inference before calibration/training even if a memory
estimate says both fit. A persisted recovery marker and deterministic scoped
container cleanup fence inference restoration; errors remain operational failures,
not safety guarantees proven by CPU tests.

The final source refresh includes two fixes after `cf09cb8`: native-container
memory attribution (`ba09d62`) and scoped inference start-limit recovery
(`f154adb`). The scheduler binds the existing, unchanged memory guard to the
verified Docker worker PID, not the Docker client PID; image/user identity and a
bounded PID lookup fail closed, while lifecycle/control still follow the client.
After trainer cleanup, inference restoration checks this specific user unit's
Result and resets only that unit if it reports `start-limit-hit`, then starts
and checks it. It does not relax restart policy or reset unrelated units.
Included fake-container regressions exercise these contracts. A subsequent
container-only no-swap cap (`--memory 105g --memory-swap 105g`) allowed calibration
and the rejected native canary to finish without weakening the generic guard.
Actual cgroup limits and fresh post-rejection recovery were read back; see
[measured validation](live-validation.md). This is not candidate-adoption proof.

Before declaring automatic learning operational, collect private real receipts:

- Normal scheduler calibration, then a real finite training cycle, nonzero finite
  updates and candidate tensor/hash changes from the incumbent, with frozen base
  and unchanged immutable seed.
- Approved native tokenizer/prefix/tool-call checks, not only fake tokenizers.
- Independent heldout gate outcome and version readback; no forced acceptance.
  Rejected changed weights prove training, not adoption or useful improvement.
- Inference stopped/container absent before training; trainer absent before
  restart; healthy **fresh** chat/tool request through 7614 after success/error,
  timeout/cancellation and proxy restart. Test undo/initial qualified seed routing.
- Old Songe history and Hermes main routing/fallbacks unchanged.

The optional real entrypoint `python -m songe.sleep.qwen4_canary --data-dir ...
--model-key qwen4-fp8-abliterated --insert-synthetic-test-canary` operates only on
an empty TEST installation while its service is stopped. It inserts labelled
synthetic practice/holdout, disables auto-dream and requests a tiny finite plan;
it changes no gate threshold. Trigger Deep Dream through the normal UI/control
path; the first request may only calibrate. Do not mix TEST history into production.
The integration handoff reports a real calibration attempt loaded the base but
failed selecting an artifact directory across Docker mount boundaries; inference
was restored. The included `artifacts/storage.py` fix scopes output beneath the
private data root and adds a regression test. The subsequent bounded native cycle trained and rejected its candidate;
that result is not an accepted update or completed unattended-learning qualification.

## CPU checks for the applied patch

In a separately provisioned source-test environment, install pytest,
pytest-asyncio, pytest-timeout, NumPy and safetensors; some meta-model tests also
require compatible Torch/Transformers/PEFT. This is not the host proxy dependency
set or a claim about the CUDA image. Override upstream CI-plugin addopts for
this standalone targeted invocation:

```bash
cd "$SONGE_SOURCE"
PYTHONPATH=src python -m pytest -o addopts='' --basetemp=.test-tmp tests/test_qwen4_astra.py
```

The preceding official-upstream application passed 35 targeted Qwen4/Inkling/
SGLang CPU tests. The measured source added a no-swap resource-limit regression;
the parent ran 165 selected CPU tests successfully on that source. The final
public patch is separately apply-checked and hash-compared with the measured source. Public recipe CI does
not reproduce that source dependency environment. Three pre-existing generic
Torch backend failures were reported on the unchanged snapshot (resume callback
arity and a waiting fixture without iterations); do not count those as Qwen4 GPU
failures or silently turn the entire upstream suite green. Public recipe checks
verify the distributed patch syntax, manifest, sanitisation and service contract;
local snapshot application is separately checked during publication preparation.
