# Verified DFlash2 draft revision

Repository: `RadixArk/Qwen4-35B-A3B-Dflash2`
Revision: **`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`**

The deployment verification recovered explicit local-download metadata for all
four files, independently recomputed the local content identifiers below, and
matched all four against the
[pinned public Hugging Face metadata](https://huggingface.co/api/models/RadixArk/Qwen4-35B-A3B-Dflash2/revision/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7?blobs=true).
This resolves the previously unknown draft revision; it is not a new GPU test or
model change. The documentation task did not download or redistribute weights.

| File | Bytes | Content identifier |
|---|---:|---|
| `model.safetensors` | 790326352 | SHA256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `config.json` | 2072 | Git blob SHA1 `b2daeb1fd1a7ba4cd3949be7a999338747fe97ee` |
| `README.md` | 3901 | Git blob SHA1 `dca082222ad56bde07ba321dde0adfa718d82777` |
| `.gitattributes` | 1519 | Git blob SHA1 `a6344aac8c09253b3b630fb776ae94478aa0275b` |

Git blob SHA1 includes Git's object header; it is not an ordinary file SHA1.
The model card still contains **no explicit licence**. A public repository or
verified hash does not confer redistribution rights. This release remains
source-only; obtain and review model permissions separately before use or any
weight redistribution. No draft/target weights are included here.
