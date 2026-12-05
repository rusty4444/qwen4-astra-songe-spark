# Official upstream versus installed source import

Patch baseline is official Sous Labs Songe commit
`1183d42f0e4d817b5e5df4d4a2a47b4263fdf37e` from
https://github.com/sous-labs/songe. The installed alpha15 import (`3a1812d` locally)
already differed from upstream in these **seven relevant source/test files**:

| File | Added / removed lines | Existing fork change |
|---|---:|---|
| `src/songe/artifacts/__init__.py` | +6 / -1 | Select Inkling adapter conversion instead of unconditional copy. |
| `src/songe/backends/torch.py` | +6 / -1 | Select supported Inkling-2 attention targets rather than all-linear. |
| `src/songe/models/inkling.py` | +95 / -0 | New model detection, seven projection mappings, strict key/A-B-pair validation and PEFT export conversion. |
| `src/songe/upstream/vllm.py` | +77 / -4 | Detect SGLang owner, choose adapter endpoints, send scoped admin headers, bind configured base identifiers, select qualified base:adapter routes and invalidate stale bindings. |
| `tests/test_inkling_vllm_adapter.py` | +93 / -0 | New key/value/metadata conversion and rejection contracts. |
| `tests/test_vllm_sglang.py` | +123 / -0 | New mocked SGLang/vLLM routes, qualified selection, resident/restart and base-binding tests. |
| `tests/test_vllm_sglang_admin.py` | +45 / -0 | New mocked env/file admin-header selection and vLLM isolation tests; credentials are fake fixtures. |

Counts compare exact upstream bytes to the installed import, before public
sanitisation or modification notices. No other `src`, `tests` or `pyproject.toml`
baseline differences were found. This is a relevant-source comparison, not a
claim that private import documentation/Git metadata reproduced upstream.

The corrected public patch includes these prerequisites plus the subsequent
Qwen4 work through measured local commit `4021752`
(`4021752320a84068f10cca8b4cb3efbcff58c258`). It changes **22 files** against
official upstream, including ten new Python files. All 222 relevant final files
(including unchanged files/assets) were compared byte-for-byte with the reviewed
final tree; only changed-file modification notices, example/test home-path
sanitisation and the private-document sdist exclusion are permitted differences.
All Python sources parsed. All 22 changed-file SHA256 values are recorded in
`patched-files.sha256`.

A clean export of the official commit passed `git apply --check` and actual
application; all result hashes matched. The measured-source export passed **36 targeted
CPU tests**: Qwen4 Astra, SGLang routing, SGLang admin and Inkling adapter suites.
These CPU checks used an existing source-test environment, no model downloads,
Docker daemon, systemd operations or GPU. Separate native canary results and
limitations are in [live validation](../docs/live-validation.md); neither those
nor the CPU checks establish candidate adoption or a reproduced training image. Apache-2.0 attribution
and upstream LICENSE remain applicable to the complete derived source.

The refresh from `cf09cb8` incorporates `ba09d62` and `f154adb`: bind memory
observation to the identity-checked native Docker worker PID without changing
the generic memory guard, and reset only the inference user unit's
`start-limit-hit` after successful trainer cleanup. The patch includes the new
PID identity/lifecycle and conditional scoped-reset regression tests. These are
fake-container CPU contracts, not live GPU or systemd recovery proof.
