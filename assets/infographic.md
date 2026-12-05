# Benchmark infographic — accessible description and provenance

![Qwen4 Astra and Songe benchmark infographic](qwen4-astra-songe-benchmarks.png)

This image summarises the measured source snapshot
[`e0e255c`](https://github.com/rusty4444/qwen4-astra-songe-spark/tree/e0e255c51d14afe482a77159ac90579d33250d7e).
It is not a new benchmark run or a claim that every experimental feature is production-ready.

## Data represented

- **Astra pilot:** 16/32 to 29/32 content-correct synthetic held-out answers;
  128 training examples and 64 training steps. Strict JSON 0/8 to 8/8,
  tool arguments 4/8 to 8/8, Python cases 0/8 to 8/8, arithmetic 4/8 to 5/8.
  Three arithmetic failures remain. JSON content was already 8/8; its improvement
  shown here is strict formatting, not JSON content fidelity.
- **Trade-off:** median decode 64.44 to 58.50 tokens/second (reported -9.21%);
  six real Hermes tasks passed in both conditions, but elapsed time increased
  from 58.14 to 67.33 seconds. DFlash2 was active in this matched comparison.
- **Context:** both conditions admitted an actual 259,946-token input and retrieved
  3/3 canaries at configured context 262,144. This is not broad long-context
  reasoning evidence or proof of four simultaneous full-context streams.
- **Songe:** one real synthetic-test optimisation iteration recorded finite loss;
  scales 1.0 and 0.5 did not pass the gate, so the candidate was rejected and
  Astra retained. Automatic learning is off; candidate adoption is not proven.
- **Looping:** CPU compatibility tests passed. GPU benchmarks were pending at
  this snapshot. No loop speed or quality gain is claimed.

Methods and caveats: [benchmarks](../docs/benchmarks.md),
[live validation](../docs/live-validation.md),
[recurrent-depth research](../docs/recurrent-depth.md).
Machine-readable labels and image digest: [infographic-data.json](infographic-data.json).

## Artwork and verification

The small hardware/circuit accent was genuinely generated in Adobe Firefly's
web app using the selected Gemini 3.1 (Nano Banana 2) model. All benchmark text,
charts and layout were separately typeset from verified measurements, rather
than entrusted to image-generated lettering. No model weights, teacher outputs,
private transcripts, host paths or private network identifiers are embedded.

The original 1376 × 768 accent's digest and Adobe Content Credentials manifest URL
are recorded in the data file. The final 1600 × 2640 PNG is a composite and is
**not** the original cryptographically credentialled Adobe file. Its own SHA256
is recorded separately. Visual review checked all displayed values, clipping,
overlap and caveat visibility; label widths were also asserted during rendering.
