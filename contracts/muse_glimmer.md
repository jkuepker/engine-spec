# Contract: Muse-Glimmer-1.5-30B-NVFP4 (`muse-glimmer-1.5-30b`)

Canonical cross-engine math, tokenizer, KV layout, quantization, speculative decoding, and verification-gate contract. Every figure below is grounded in live repository sources; fields not pinned in repo docs are marked `TBD`.

**Primary Sources:**
- `stator/docs/plans/2026-12-18-muse-glimmer-15-contract.md`
- `armature/src/tokenizer/muse_glimmer_specials.hpp`
- `stator/STATE.md` (Wave G1–G10, `main @ 7e22283`)
- `dynamo/STATE.md` (`mg15-v1.0.0`, `main @ 490a435+`)
- `engine-parity.yaml`

---

## 1. Architecture & Geometry (Text-Only v1)

| Parameter | Value | Notes |
|---|---:|---|
| `num_hidden_layers` (`L`) | `52` | `[SWA, SWA, SWA, Full] × 13` (`39` SWA + `13` Full) |
| `hidden_size` (`H`) | `6656` | Divisible by `128` and `16` |
| `intermediate_size` (`I`) | `19968` | SwiGLU; `TP=2`: `9984` / rank |
| `num_attention_heads` / `num_kv_heads` / `head_dim` | `32` / `2` / `128` | GQA `16:1`; `TP=2`: `16` Q / `1` KV per rank |
| `vocab_size` (`V`) | `202048` | `tie_word_embeddings = false`; `TP=2`: `101024` / rank |
| `sliding_window` | `2048` | On `l % 4 != 3` (`39` layers), inclusive `[max(0, pos-2047), pos]` |
| `max_position_embeddings` | `1048576` | |
| `rope_theta` | `500000.0` | NeoX `rotate_half` on SWA (`l % 4 != 3`); **NoPE** on Full (`l % 4 == 3`) |
| `rms_norm_eps` | `1e-5` | `embed_norm`, `input_layernorm`, `pre_feedforward_layernorm`, QK norm, final `norm` |
| `post_norm_eps` | **`1e-8`** | `post_attention_layernorm`, `post_feedforward_layernorm` (NOT `1e-5`) |
| `qk_scale_factor` | `3.87` | Applied to `Q` after weightless QK RMSNorm (on top of `1/sqrt(128)`) |
| `output_multiplier` | `0.19611613513818404` | `1 / sqrt(6656 / 256)` — applied before softcap |
| `final_logit_softcapping` | `20.0` | `20 * tanh(logits * output_multiplier / 20)` |

- **Norm flavor trap:** `model.language_model.norm` is **standard** RMSNorm (`x * w`). All 4 per-layer norms (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`) are **centered** RMSNorm (`x * (1 + w)`). Target `embed_tokens` applies weightless `RMSNorm_noscale(h, 1e-5)`; DFlash-2 drafter uses **raw** (un-normed) `embed_tokens`.
- **Vision tower (`model.vision_*`):** skipped in text-only v1.
- **Note on family wire IDs:** `stator` uses `ModelFamily::MuseGlimmer = 4` (`TokenizerKind = 5`); `dynamo` uses `ModelFamily::MuseGlimmer = 3` (`TokenizerKind = 4`) — adapters decode raw `family_wire` directly.

## 2. Tokenizer & Control Literals (`glimmer_1_5`)

- **Loader / pre-tokenizer:** `o200k`-style `Split` + `ByteLevel(add_prefix_space=false, use_regex=false)`, `ignore_merges = true`.
- **Canonical special IDs (`vocab_size = 202048`):**
  - `<|begin_of_text|>` (BOS): `200000`
  - `<|end_of_text|>` (EOS, stop): `200001`
  - `<|eom|>`: `200007`
  - `<|eot|>` (stop): `200008`
  - `<|finetune_right_pad|>` (PAD): `200018`
  - `<|start|>`: `200022`
  - `<|message|>`: `200023`
  - DFlash-2 mask token: `201818`
- **Channels:** `to=self` → Reasoning, `to=commentary` / `to=user` → Content, `to=<tool_name>` with `<atem:function_calls>...</atem:function_calls>` → tool call.
- **`enable_thinking=false`:** implemented in `armature` `muse_glimmer_template.cpp` (verified live on `stator` `fleetq #20488` and `dynamo` `3ffa185`).

## 3. KV / State Layout

- `39` SWA layers (window `2048`) + `13` Full-attention layers (NoPE), `Hkv = 2`, `Dh = 128`.
- Physical pool sizing / quantization layout: `TBD` across peer engines (`magneto` not yet ported).

## 4. Quantization Tiers

- **ModelOpt `NVFP4_G16`:** low nibble = even col, high nibble = odd col, E2M1 LUT `{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, ...}`, `w = e2m1 * fp8_e4m3(weight_scale[r, k/16]) * weight_scale_2`.
- **Checkpoints:** target `17.43 GB` (`~15.6 GB` text-only), assistant `1.87 GB`.
- **Engine matrix (`engine-parity.yaml`):** `stator` (supported: `NVFP4`, `MXF4-prefill-T1`), `dynamo` (`in_progress` in matrix; `STATE.md` records `mg15-v1.0.0` verified @ `490a435+`), `magneto` (`planned`).

## 5. Speculative Decoding (`DFlash-2`)

- **Geometry:** `5` layers, `H = 6656`, `I = 19968`, `Hq = 32`, `Hkv = 8` (`TP=2`: `16/4`), `Dh = 128`, `eps = 1e-5`, `rope_theta = 500000`, `sliding_window = 2048`, `is_causal = false`.
- **Block & taps:** `block_size = 16` (`max_draft_k = 15`), `mask_token_id = 201818`, `target_layer_ids = [1, 13, 25, 37, 49]`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`.
- **Do-not-retry lesson (`engine-parity.yaml`):** NEVER use `S=256` SVD drafter `lm_head` screen (`lm_head` is full-rank; acceptance collapses `4.92 -> 1.97 tok/step`). Use `flat32` (`tree_nodes=31..32`) rather than best-first `smart_tree`.

## 6. Verification Gates & Recorded Baselines

- **`stator` Wave D+E (`engine-parity.yaml`, `7c4fa52`):** BB `64.7 tok/s` (`65.5` peak), GSM8K-50 `0.980` (`49/50`).
- **`stator` Wave G10 (`STATE.md`, `7e22283`, `fleetq #20506`):** BB `89.80 tok/s` (`g10_pure_v6_bt2`; 3-run `bt2` mean `86.4 tok/s`), GSM8K-50 `0.980` (`49/50`), `T=0` `3/3` exact with `STATOR_NO_MG_TREE_ATTN_MMA=1` (default `tree_attn_mma=1`: `0/3` expected few-ulp tiling delta).
- **`dynamo` `mg15-v1.0.0` (`STATE.md`, `#20417/#20418/#20420`):** `G1a` `3/3` bit-identical, `G1b`/`G3` `10/10` `0-bit` parity, GSM8K-25 `--thinking on` `0.960` (`24/25`), BB `21.1 tok/s` (`suffix+dflash2`).
- **`KL21` canonical thresholds:** `TBD` (no numeric gate ceiling pinned in repo docs yet).
