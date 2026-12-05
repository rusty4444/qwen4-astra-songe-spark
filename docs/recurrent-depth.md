# Recurrent depth: research and a measured native FP8 spike

## Local result: compatible, but do not promote the supplied bridges

A custom native Transformers no-cache reference port now runs T1/T2/T3 on the
pinned abliterated FP8 base, with and without the immutable Astra adapter. It
uses the published trained T2/T3 sidecars, not untrained layer repetition.
Native T1 matched stock logits exactly in both model conditions. Frozen parameter
storage checks passed; no base merge or NVFP4 conversion occurred.

The first six simple diagnostics had ceiling scores: all six arms passed 6/6,
both content and strict formatting (36 completed cases). A follow-up therefore
used **all eight pre-existing held-out decimal-arithmetic cases**, with unchanged
machine-computed oracles, not a selection of favourable loop results. All 48
family/depth/case combinations were independently recounted and regraded:

| Native reference mode | Base correct | Astra correct | Astra eight-task elapsed |
|---|---:|---:|---:|
| T1 / stock | 5/8 | 5/8 | 5.67 s |
| T2 / trained bridges | 4/8 | 3/8 | 7.92 s |
| T3 / trained bridges | 4/8 | 4/8 | 10.07 s |

Strict and content scores agreed in this follow-up; no output hit its token cap.
These were short, deterministic, non-thinking decimal tasks, one serial sweep
per arm. They are not AIME, a broad reasoning benchmark, or evidence against
all recurrent-depth methods. They do show **no local gain and some regressions**
from transferring these particular published bridges to this model/adapter.

**Decision:** leave the existing Astra/DFlash2 profile selected. Prioritise
better verified-data training of the ordinary attention LoRA, which can use the
existing serving path. Adapting loop bridges remains a separate experiment.

### What this test did—and did not—prove

- Trained bridge source: `sliderforthewin/Looped-Qwen4-35B-A3B` at
  `7b08957d6bf36562a825e3c248285c37f6c361b6`, separately folded T2/T3 MLX
  sidecars. File digests, all keys/shapes and actual mixed dtypes were checked;
  sidecar values were mapped losslessly into FP32 buffers. This does not recover
  the canonical FP32 training master or prove cross-runtime logit equivalence.
- Core `[12:28)` reuses frozen original layers and any Astra wrappers; prelude
  and coda run once. Native `ple_layer_ids=[2]` is one-indexed, so PLE is at
  physical decoder index 1. Four HC streams are preserved.
- All passes run with no KV/GDN cache and recompute the full growing prefix.
  The timings above are **not** comparable to the production cached SGLang +
  DFlash2 throughput table. This is not an SGLang cache/scheduler integration.
- No loop-aware DFlash2, ReplaySSM, multimodal path, real agent/tool execution,
  concurrency or near-limit 256K loop test was qualified. The earlier base/Astra
  serving-context result must not be attributed to this loop port.
- Both GPU runs restored ordinary inference and verified fresh exact replies
  from the qualified Astra endpoint and the Songe proxy. The experimental GPU
  container was removed before the shared GPU claim was released.
- An initial harness attempt loaded the native text-only causal model but
  incorrectly required the outer multimodal wrapper; it failed before loop
  generation, then recovered. Narrow wrapper-form regressions were added before
  the successful rerun. That failed attempt is not scored as model inaccuracy.

The infographic is explicitly pinned to its earlier `e0e255c` snapshot, where
loop GPU results were pending; this section contains the subsequent result.

## Earlier source review

The assessment below predates the local GPU runs above; its pending items describe that earlier stage.


### Verdict

**Promising for difficult coding/math, but not a drop-in speed upgrade.** This read-only review has not changed the running Astra/DFlash2 deployment or the Songe work. I inspected the article, model card and scorecard at `jasontitus/loopedqwen` commit `33bc0dacf2509f761767db10661c7701b78a5907`.[1][2][3]
The engine playbook and implementation informed the cache and runtime compatibility review.[4][6]

### What it changes

The method repeats middle layers L12–27, carrying information between passes through learned four-stream workspace-entry and cross-pass mixers. Four streams means internal HyperConnection channels, not four requests or agents.[1][2]

The winning checkpoint has zero active *layer LoRA* weights, but is **not training-free**: its inter-pass bridges were trained, and validation selected step 40. The 22.8 MB bundle is a Sushi sidecar; the canonical vLLM checkpoint is listed as 104.6 MB. Neither is a normal PEFT adapter to load through SGLang's LoRA endpoint.[2]

From the documented 40-layer/16-layer-core geometry, T=2 means 56 layer applications and T=3 means 72, or 80% more layer applications than stock. This is a compute-count derivation, not a measured 80% latency penalty. Frozen weights are shared, but per-pass attention/indexer/GDN state owners are distinct.[2][6]

### Published evidence and caveats

These are **author-reported results on official Qwen FP8**, not independent results on this abliterated base plus Astra adapter.[3]

| Evaluation | Stock | T=3 |
|---|---:|---:|
| Selected LiveCodeBench cases |29/60|40/60|
| AIME 2024 |26/30|28/30|
| BFCL tool calling |108/120|112/120|
| Pooled scorecard cases |561/681|585/681|

The eight-suite macro average rises 75.37% → 81.08%, but “zero regressions” is **suite-level**, not per-problem: the scorecard includes 14 LiveCodeBench gains and three losses. Summing reported paired counts gives 34 gains and 10 losses, net 24. Stock and loop-disabled control also differ per suite (LiveCodeBench 29/60 versus 24/60) despite identical pooled totals; the authors discuss sampling noise. Equal totals alone do not prove prediction parity.[3]

LoopCD is a separate factor: T=3 plus LoopCD scores 584/681 versus 585/681 for T=3 alone, while improving some subsets. It is not universally beneficial.[3]

The headline thousand-token/second figures are **aggregate H100 throughput**, not interactive Spark rates. Their LiveCodeBench throughput falls from 2,495 tok/s stock to 1,121 tok/s at T=3—55.1% lower aggregate throughput. Fewer generated tokens do not guarantee less elapsed time.[3]

### Fit with this setup

- **FP8:** compatible in principle; their NVIDIA evaluation already uses FP8. No NVFP4 migration is required.[3]
- **SGLang:** the inspected implementation is a vLLM architecture plugin, not a flag for this SGLang profile. A port or separate service would be needed.[4][6]
- **256K:** their playbook example uses `max_model_len=36864`, high concurrency and disabled prefix caching. It does not prove this project's actual 262,144-token support. The source isolates per-pass QSA/indexer/GDN caches; a small bridge checkpoint does not mean small total cache/state overhead.[4][6]
- **DFlash2/ReplaySSM:** the inspected Qwen4 launch and scorecard do not establish this combined configuration. Draft acceptance, state rollback for every recurrent pass, numerical behaviour and latency require validation.[3][4][6]
- **Astra:** coexistence is architecturally plausible but unverified. Bridges tested on official weights may not transfer unchanged to an abliterated base plus Astra. Attention LoRA inside the repeated core affects every pass, so this combination is a new experiment.
- **Songe:** the proven native reference/training path is stock Qwen4. Serving a loop while training without it introduces a train/serve mismatch; automatic learning needs a matching loop-aware backend or must remain off for a separate looped profile.
- **Workload:** their coding/math evaluation uses long reasoning budgets; the current provider defaults to thinking off. A fair comparison must control both reasoning policy and recurrence.[3][4]

### Recommended gate

Finish the current Songe integration first. If a later experiment is authorised, use a separate accuracy-oriented profile:

1. Pin code, bridge weights and base provenance; first reproduce the supplied official FP8 reference.
2. Test deterministic stock/loop-disabled parity. Separate recurrence, Astra and LoopCD factors.
3. Compare T=1/2/3 on independently graded coding, arithmetic, actual tools and real Hermes tasks; retain paired failures and repeat stochastic runs.
4. Measure single-request latency, TTFT, output tokens, concurrency, cache behaviour and unified-memory headroom—not just aggregate throughput.
5. Repeat actual 259,946-token admission/retrieval at each depth. Do not truncate or infer four full-context streams from one probe.
6. Verify native/served effects, speculative rollback, seed-preserving Songe updates and recovery before changing defaults.

**Recommendation:** keep the stable FP8/Astra/DFlash2 setup. Treat recurrent depth as a potential second, slower hard-coding/math mode until local accuracy-per-second and 256K tests justify it.

### Sources

[1] https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth
[2] https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B
[3] https://raw.githubusercontent.com/jasontitus/loopedqwen/33bc0dacf2509f761767db10661c7701b78a5907/docs/SCORECARD_QWEN4_35B.md
[4] https://raw.githubusercontent.com/jasontitus/loopedqwen/33bc0dacf2509f761767db10661c7701b78a5907/docs/QWEN4_ENGINE_OPTIMIZATIONS.md
[6] https://raw.githubusercontent.com/jasontitus/loopedqwen/33bc0dacf2509f761767db10661c7701b78a5907/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py
