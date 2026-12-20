# Contract: DeepSeek-V4.1-Flash-1214 (`deepseek-v41`)

Canonical cross-engine math, tokenizer, KV layout, quantization, speculative decoding, and verification-gate contract. Every figure below is grounded in live repository sources; fields not pinned in repo docs are marked `TBD`.

**Primary Sources:**
- `stator/docs/plans/2026-12-16-deepseek-v41-math-contracts.md`
- `armature/src/tokenizer/deepseek_v41_specials.hpp`
- `engine-parity.yaml`

---

## 1. Architecture & Geometry (Text-Only v1)

| Parameter | Value | Notes |
|---|---:|---|
| `vocab_size` (`V`) | `129280` | `bos=0`, `eos=1`, `pad=2`, `image_token_id=129264` |
| `hidden_size` (`D`) | `5120` | `D / 128 = 40` Hadamard blocks |
| `num_hidden_layers` (`L`) | `40` | Encoder `0..19`, Decoder `20..39` |
| `num_attention_heads` (`H`) | `64` | `TP=2`: `32` / rank |
| `num_key_value_heads` / `head_dim` | `1` / `512` | Shared `K = V` latent row; `448` NoPE + `64` RoPE |
| `q_lora_rank` / `o_lora_rank` | `1280` / `1024` | `o_groups = 8` (`wo_a.slice.g: 4096->1024`, `wo_b: 8192->5120`) |
| `rms_norm_eps` | **`1e-20`** | Norms, mHC norms, compressor, indexer `k_norm`, Engram gate norm |
| `max_position_embeddings` | `1048576` | |
| `rope_theta` / `compress_rope_theta` | `10000` / `160000` | YaRN (`factor=16, orig=65536, beta_fast=32, beta_slow=1`) on `ratio > 0` |
| `sliding_window` (`W_swa`) | `128` | `[max(lo, q-127), q]` inclusive |
| `compress_ratios` | `[0,0, 2×18, 1×20, 0×3]` | `0` = SWA only (`0,1,mtp.0..2`); `2` = encoder `2..19`; `1` = decoder `20..39` |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | Shared compressed KV cache |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | Lightning indexer: `n_heads=32, hd=128, topk=512` |
| `candidate_source_layer_id` | `20` | Top `2048` blocks of size `8` (`16384` positions) |
| `hc_mult` / `sinkhorn_iters` / `hc_eps` | `4` / `20` / `1e-6` | Delayed mHC; `hc_post_alpha = 2.0` |
| MoE | `384` routed (`top-6`) + `1` shared | `moe_intermediate = 2304`, `routed_scaling = 1.5`, `swiglu_limit = 10.0` |
| Engram | `layers [1, 14]`, `max_ngram = 4`, `vocab = 16M`, `8` heads × `256` | `95 GiB/rank` local NVMe shards (`engram-l{1,14}-r{0,1}of2.bin`) |

- **Ignored tensors (`--skip-vision`):** `vision.*`, `aligner.*`, `image_*`, `*.ffn.gate.bias_vl`, `*.attn.compressor.ape`.
- **Engine matrix (`engine-parity.yaml`):** `stator` (`supported`, `2× GB10` `TP=2`), `magneto` (`not_applicable` — exceeds 64 GiB VRAM), `dynamo` (`not_applicable` — single Mac workstation).

## 2. Tokenizer & Control Literals

- **Loader / pre-tokenizer:** Byte-level BPE (`128000` BPE ranks + `1280` added = `129280`, `127741` merges; `armature/src/tokenizer/deepseek_v41_loader.cpp`, `pretok_deepseek_v41.cpp`).
- **Key literals** (resolved by literal): `<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`, `<｜▁pad▁｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`, `｜DSML｜`.
- **DSML spacing requirement:** V4.1 uses **spaced** tag names (`<｜DSML｜ calls>`, `<｜DSML｜ invoke name="…">`, `<｜DSML｜ parameter name="…" string="true|false">`).

## 3. KV / State Layout

- Shared latent KV (`1` KV head × `512` dim) owned by `kv_source_layer_ids = [2, 8, 14, 20]`.
- SWA layers maintain window `128`; compressed ratios `2` (`2..19`) and `1` (`20..39`).
- Lightning indexer cache on `index_source_layer_ids`.

## 4. Quantization Tiers (`Mia-AiLab-EXL3-2.5bpw`, `171.27 GiB`)

- **EXL3 v1.7.1 `mul1` (`0x83DCD12D`), block-128 Sylvester WHT:**
  - `2.5 bpw`: backbone routed experts (`layers.0..39.ffn.experts.*`)
  - `3.0 bpw`: DSpark `mtp.0..2` EXL3 tensors
  - `5.0 bpw`: backbone attention linears + shared experts
  - `6.0 bpw`: `lm_head` (`5120 -> 129280`) + indexer `wq_b` (`1280 -> 4096`)
- **Plain `F16` linears (NOT EXL3 in 1214):** `engram.wkv`, `compressor.wkv`, `compressor.wgate`, `indexer.wk`.
- **`TP=2` rule:** split boundaries along `K` or `N` MUST be multiples of `128` (`8` trellis tiles of `16`).
- **Other listed quants (`engine-parity.yaml`):** `NVFP4`, `FP8`.

## 5. Speculative Decoding (`DSpark` `mtp.0..2`)

- `3` MTP layers, `dspark_block_size = 5`, `noise_id = 128799`, `target_layer_ids = [37, 38, 39]`, `markov_rank = 256`, `128` routed experts (`top-3`) + `1` shared.
- Markov head: `markov_w1` (`BF16 [129280, 256]`), `markov_w2` (`F16 -> BF16 [129280, 256]`), `confidence_head.proj` (`F16 -> F32 [5376]`).

## 6. Verification Gates & Recorded Baselines

- **Reference oracle:** `stator/tools/eval/dsv41_reference.py`.
- **`KL21` / `T=0` / BetterBench / GSM8K baselines:** `TBD` (`engine-parity.yaml` has `betterbench_tok_s: null`, `gsm8k: null` on `stator`).
