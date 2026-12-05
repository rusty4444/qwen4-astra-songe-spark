# Publication handoff and local validation

## Executed for this source release

`bash scripts/check.sh` completed successfully on the local macOS host:

- 46 training pipeline/masking/kernel-cache tests passed.
- 20 recipe/publication/patch tests passed (66 CPU tests total).
- Bash syntax checks passed for every supplied shell script.
- Fake teacher/container fixtures only; no teacher API, GPU training or serving
  inference was invoked by these tests.
- Geometry contract tests used fake SGLang interfaces; the actual pinned-SGLang
  pool/slicing integration test remains a separate environment-dependent check.
- Publication checks reject bundled weights/corpus/log/private-state files,
  personal host paths, common private IPv4 addresses and private-key blocks,
  and verify local Markdown links. This bounded check is not a full secret scan.
- `git diff --cached --check` passed for the prepared source tree.
- The 18-file Songe patch was applied to an isolated export of imported snapshot
  `3a1812d`; every result matched the sanitised `cf09cb8` implementation plus
  modification notices and private-document sdist exclusion. All patched Python
  files parsed, and all 18 public SHA256 manifest entries matched.
- Original upstream Git object applicability and Linux systemd execution remain
  unverified; the service template is checked structurally, not run on macOS.
- The copied serving script and its parent had identical SHA256:
  `05a1c3dbe1a4850ea4e6e6b9499f024a7265b8079e54b331279dfe214976af79`.
  The parent deployment script was not modified.

## Required parent review before public publication

- Re-run checks after adding the final Songe learning patch/config. Do not turn
  pending requirements into success claims without actual GPU receipts/readback.
- Review all staged content and the fresh neutral Git history for private data;
  no existing project history, raw logs, teacher outputs or weights are included.
- Retain remaining build gaps despite recovered historical Dockerfiles: missing
  SpecForge/template build context and full locks, untested rebuild, external
  memory-guard dependency (licence review pending), and uncaptured draft revision.
- Upstream URL is recovered from Songe project metadata/README and notices are
  retained. Verify patch applicability to the original upstream Git object; only
  the imported installed-source snapshot was available for local application.
- Confirm exact qualified routing and seed/current continuation, evaluate/adopt,
  reject/undo, timeout/cancel cleanup, inference restart and fresh request health.
- Confirm old Songe 7613/history and Hermes defaults/fallbacks are unchanged.
- Enable a private security-reporting route and review third-party licences and
  teacher terms. Decide separately whether any adapter/data may be distributed.
- Publish only this source repository. No remote was configured and no repository
  creation, network push or deployment change was performed by this task.

These checks establish a source/test handoff, not a newly reproduced GPU system.
