# Publication handoff and local validation

## Executed for this source release

`bash scripts/check.sh` completed successfully on the local macOS host:

- 46 training pipeline/masking/kernel-cache tests passed.
- 23 recipe/publication/patch/asset tests passed (69 CPU tests total).
- Bash syntax checks passed for every supplied shell script.
- Fake teacher/container fixtures only; no teacher API, GPU training or serving
  inference was invoked by these tests.
- Geometry contract tests used fake SGLang interfaces; the actual pinned-SGLang
  pool/slicing integration test remains a separate environment-dependent check.
- Publication checks reject bundled weights/corpus/log/private-state files,
  personal host paths, common private IPv4 addresses and private-key blocks,
  and verify local Markdown links. This bounded check is not a full secret scan.
- `git diff --cached --check` passed for the prepared source tree.
- Corrected 22-file Songe patch: checked/applied in a clean export of official
  upstream `1183d42f0e4d817b5e5df4d4a2a47b4263fdf37e`. All 22 manifest hashes match;
  all 222 relevant source/test/project files match measured final `4021752` except
  documented sanitisation/notices/sdist exclusion. All 200 Python files parsed.
- The refreshed measured-source tree passed 36 targeted Qwen4/Inkling/SGLang CPU tests,
  including native-container PID binding and scoped start-limit reset fixtures.
  The generic memory guard is byte-identical to official upstream. These new
  fixtures do not themselves prove GPU behaviour. Separate actual native
  calibration, training, rejection and post-rejection recovery are documented in
  [live validation](live-validation.md), with adoption explicitly unproven.
- The neutral service template is checked structurally, not run on macOS. The
  separate deployed Linux user-service path was exercised; a shutdown timeout
  remains a disclosed failure, not an all-path reliability pass.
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
  memory-guard dependency (licence review pending). Draft revision is now pinned
  and independently verified; its card still lacks an explicit licence.
- Upstream URL is recovered from Songe project metadata/README; original upstream
  checkout/applicability and complete final-source equivalence are now verified.
  The earlier installed import included seven pre-existing interoperability files;
  those prerequisites and their tests are included in the corrected patch.
- Confirm exact qualified routing and seed/current continuation, evaluate/adopt,
  reject/undo, timeout/cancel cleanup, inference restart and fresh request health.
- Confirm old Songe 7613/history and Hermes defaults/fallbacks are unchanged.
- Enable a private security-reporting route and review third-party licences and
  teacher terms. Decide separately whether any adapter/data may be distributed.
- Publish only this source repository. No remote was configured and no repository
  creation, network push or deployment change was performed by this task.

These checks establish a source/test handoff, not a newly reproduced GPU system.
