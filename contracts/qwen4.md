# Contract: Qwen4-35B-A3B (`qwen4-35b-a3b`)

Canonical cross-engine math, tokenizer, KV layout, quantization, speculative decoding, and verification-gate contract. Every figure below is grounded in live repository sources; fields not pinned in repo docs are marked `TBD`.

**Primary Sources:**
- `dynamo/docs/plans/2026-12-04-qwen4-math-contracts.md`
- `armature/src/tokenizer/qwen4_specials.hpp`
- `dynamo/scripts/p6_parity_35b.sh`
- `stator/STATE.md` (`v0.25.0` / `v0.24.0`)
- `magneto/STATE.md` (Phase 33)
- `engine-parity.yaml`

---

## 1. Architecture & Geometry

| Parameter | Value | Notes |
|---|---:|---|
| `hidden_size` (`D`) | `2048` | |
| `vocab_size` (`V`) | `248320` | `248044` BPE + `276` special/reserved |
| `num_hidden_layers` (`L`) | `40` | `30` `linear_attention` (GDN) + `10` `full_attention` (QSA) |
| Full attention layers (0-based) | `{3,7,11,15,19,23,27,31,35,39}` | `full_attention_interval = 4` |
| `num_attention_heads` / `num_kv_heads` / `head_dim` | `16` / `2` / `256` | GQA ratio `8:1` |
| RoPE | `rope_theta = 1e7`, `partial_rotary_factor = 0.25` | `64` rotary dims, `mrope_section = [11,11,10]`, interleaved |
| `max_position_embeddings` | `1048576` | |
| GatedDeltaNet (GDN) | `H_qk = 16`, `H_v = 32`, `d_k = d_v = 128`, `conv K = 4` | `output_gate_type = sigmoid`, FP32 state |
| MoE | `E = 256`, `top_k = 8`, `I = 512`, `shared I_s = 512` | `norm_topk_prob = true` |
| Hyper-Connections (HC) | `hc_count = 4`, `hc_lowrank = 256` | Replaces `input_layernorm` / `post_attention_layernorm` / final `norm` |
| QSA Indexer | `n_heads = 4`, `kv_heads = 1`, `head_dim = 128`, `budget = 2048`, `compress_ratio = 4` | |
| PLE (n-gram embedding) | `ple_layer_ids = [2]` (`layers.1`), `dim = 2048`, `conv K = 4`, `ngram = 3`, `128` shards | `FP8 E4M3` + single BF16 `weight_scale`, `19.074 GiB` unwired |
| `rms_norm_eps` / `l2norm eps` | `1e-6` / `1e-6` | PLE gate clamp `1e-6` inside `sqrt(max(\|g\|, 1e-6))` |
| `tie_word_embeddings` | `false` | `embed_tokens` and `lm_head` both `[248320, 2048]` |

- **Numerical invariants:** FP32 accumulation for dots, reductions, norms, softmax, GDN state, conv, router, and HC mixes. Under `--strict-rows-exact`, GDN verify rows (`R = 1..8`) run the recurrent rule token-by-token (commit by replay) for bitwise `1-row == R-row` parity.
- **Vision tower (`model.visual.*`, `333` tensors, `893 MB`):** skipped in text-only serving.

## 2. Tokenizer & Control Literals

- **Loader / pre-tokenizer:** HF BPE (`armature/src/tokenizer/hf_bpe_loader.cpp`, `pretok_qwen4.cpp`); canonical vocab `248320` (`248044` BPE + `276` reserved/specials).
- **Key literals** (resolved by literal): `<|endoftext|>` (`bos=eos=pad=248044`), `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`.
- **Note:** `magneto` currently retains `models/qwen4/src/qwen4_chat.cpp` for `T=0` parity (`engine-parity.yaml`).

## 3. KV / State Layout (per sequence)

- **GDN recurrent state (ping-pong):** `2 × [30, 32, 128, 128]` FP32 (`2 × 60 MiB`).
- **GDN conv state (ping-pong):** `2 × [30, 3, 8192]` BF16.
- **Full-attention KV pool:** `[10, 2, T, 2, 256]` BF16 (`20 KiB/token`, demand-paged).
- **PLE short-conv state:** `[9, 8192]` BF16 + `[2]` I32 n-gram context.

## 4. Quantization Tiers

- **Upstream FP8 checkpoint (`60.16 GB`, `33` shards):** `FP8 E4M3` `128×128` block-scaled (`weight_scale_inv` F32) on routed experts (`40` trunk + `mtp.layers.0`); `FP8 E4M3` per-tensor on PLE n-gram table; BF16 everywhere else.
- **Engine matrix (`engine-parity.yaml`):**
  - `magneto`: `FP8`, `FITQ-5.00bpw`, `FITQ-v1.0.3`, `EXL3-4.36bpw-v3`, `EXL3-INT8-4bpw`, `EXL3-INT8-3.4bpw-moe`, `EXL3-INT8-3.2bpw-moe34`
  - `dynamo`: `DynamoQ`, `DynamoQ-Q4`, `DynamoQ-v2`, `FP8-Block128`, `FITQ-5.00bpw`
  - `stator`: `NVFP4`, `FP8`, `BF16`

## 5. Speculative Decoding

- **Built-in MTP:** `1` full-attention layer (`mtp.layers.0`), shares `embed_tokens` and `lm_head` with trunk.
- **DFlash-2:** `5` layers, `H = 2048`, `I = 6144`, `Hq = 16`, `Hkv = 2`, `hd = 128`, `taps = [19,23,27,31,35]`, `mask_id = 248077`, `output_row_offset = 1`.
- **Supported modes (`engine-parity.yaml`):**
  - `magneto`: `mtp`, `dflash2-fitq-6.00bpw`, `dflash2-fitq-t6`, `dflash2-q4_0`, `dflash-tree`
  - `dynamo`: `mtp`, `suffix+mtp`, `suffix+dflash2`, `nax-draft-16`, `nd16-v2-litetree`, `solospec`
  - `stator`: `mtp`, `dflash2-nvfp4`, `suffix+dflash2`, `solospec`

## 6. Verification Gates & Recorded Baselines

- **G1 determinism:** `3× golden-dump` canonical JSON (`eval_ms` stripped) byte-identical (`0-bit`).
- **G2 KL21 (`nonfinite == 0`):**
  - `dynamo` `p6_parity_35b.sh` ceiling: `<= 0.213097` (strict long soft gate `0.050`). Recorded: `FITQ-5.00bpw` short `0.110882` / long `0.029105`; `DynamoQ` `0.129653` / `0.056765`; `DynamoQ-Q4` `0.249545` / `0.101671`.
  - `stator` `v0.24.0` TP=2 KL21: short `0.202923` / long `0.110569` (ceilings `<= 0.215` / `<= 0.130`; `v0.25.0` deferred).
  - `magneto` Phase 33 FITQ v1.0.3: `4/4 KL21` PASS (`0/13` misses, `0` nonfinite).
- **G3 `T=0` parity:** `10/10` exact `0-bit` across `--spec off` vs enabled drafter modes (`p6_parity_35b.sh`, `stator` `v0.25.0`, `magneto` P33 `8/8 TP=2`, `6/6 1×`).
- **GSM8K / BetterBench (`engine-parity.yaml`):**
  - `magneto` (P33 FITQ v1.0.3 TP=2): BB `312.1 tok/s`, GSM8K `0.960`
  - `dynamo` (Phase V FITQ-5.00bpw `suffix+dflash2`): BB `116.0 tok/s`, GSM8K `0.920` (prior `DynamoQ` `nd16-v2`: BB `153.7`, GSM8K `1.000`)
  - `stator` (`v0.25.0` DFlash2 NVFP4 TP=2): BB `163.4 tok/s`, GSM8K `0.960` on `v0.24.0` (`v0.25.0` deferred)
