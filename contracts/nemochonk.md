# Contract: NemoChonk-Nano-95B-A7B-Preview (`nemochonk-95b-a7b`)

Canonical cross-engine math, tokenizer, KV layout, quantization, speculative decoding, and verification-gate contract. Every figure below is grounded in live repository sources; fields not pinned in repo docs are marked `TBD`.

**Primary Sources:**
- `magneto/docs/plans/2026-12-18-nemochonk-architecture.md`
- `armature/src/tokenizer/nemochonk_specials.hpp`
- `magneto/STATE.md`
- `engine-parity.yaml`

---

## 1. Architecture & Geometry (Text-Only v1)

| Parameter | Value | Notes |
|---|---:|---|
| `dim` | `3072` | |
| `vocab_size` | `262144` | `unemb_logits_in_fp32 = true` |
| Hybrid layer pattern | `72` sublayers → `40` blocks | `32` GDP (`M`) + `8` DSA (`*`), `4` dense FFNs (`-`), `28` Shortcut Latent MoEs (`E`) |
| Pattern string | `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` | DSA sublayers `{5,12,21,30,39,48,57,64}`; dense FFNs `{1,3,69,71}` |
| Wide residual | `num_residuals = 3`, `wide_embedding = false`, `max_forget = 0.1` | `w[s] = 2*sigmoid(write_logit[s])`, `r[s] = 1 - 0.1*sigmoid(-retention_logit[s])` |
| GDP (32 layers) | `n_qk = 24`, `n_v = 24`, `d_k = 128`, `d_v = 64`, `H_r = 3`, `conv = 4` | Rank-3 Householder recurrence on FP32 `S[h, 64, 128]` |
| DSA Sparse MQA (8 layers) | NoPE, `n_q = 16`, `n_kv = 1`, `hd = 256`, `scale = 1/16` | Indexer: `4` heads × `128`, `topk = 2048`, `eps = 1e-6`, full LayerNorm |
| Dense FFN (4 layers) | `dim = 3072`, `hidden = 12288` | `clamped_relu2(x) = max(0, 16 * tanh(x / 16))^2` |
| Shortcut Latent MoE (28 layers) | `512` routed (`top-10`) + shared (`3072->4096->3072`) | `down_proj 3072->768`; router `sigmoid + bias`, scale `3.16f`, lower ID tie-break |
| `rms_norm_eps` | `1e-5` | Gated RMSNorm (`norm_before_gate = false`, `group_size = 64`, `silu`) |

- **Vision encoder (`3.110 GiB`):** skipped; text-only footprint `55.83 GiB` (`44.625 GiB` MXFP4 experts + `4.133 GiB` attn/GDP + `3.0 GiB` embed/output + `1.395 GiB` shared MoE + `0.596 GiB` dense FFNs).
- **Engine matrix (`engine-parity.yaml`):** `magneto` (`supported`, `2× R9700 TP=2`), `dynamo` (`planned` — disk space constraint at matrix write time; `dynamo/STATE.md` notes `~1.3 TiB` free now), `stator` (`planned` — `spark2 /mnt/models` NFS hung).

## 2. Tokenizer & Control Literals (Mistral Tekken v15)

- **Loader:** `armature/src/tokenizer/nemochonk_loader.cpp` (`default_num_special_tokens = 1000`).
- **Fixed control IDs:**
  - `<unk>`: `0`, `<s>` (BOS): `1`, `</s>` (EOS): `2`
  - `[INST]` / `[/INST]`: `3` / `4`
  - `[AVAILABLE_TOOLS]` / `[/AVAILABLE_TOOLS]`: `5` / `6`
  - `[TOOL_RESULTS]` / `[/TOOL_RESULTS]`: `7` / `8`
  - `[TOOL_CALLS]`: `9`, `[IMG]`: `10`, `<pad>`: `11`
  - `[SYSTEM_PROMPT]` / `[/SYSTEM_PROMPT]`: `17` / `18`
- Other control tokens (`[THINK]`, `[/THINK]`, `[ARGS]`, `[CALL_ID]`, ...) resolved by literal.

## 3. KV / State Layout (`2× R9700 TP=2`)

- **BF16 trunk + MXFP4:** `~27.2 GiB/card` (`+0.875 GiB` MTP), `256 MiB` KV + `12 MiB` GDP state at `32K/slot`.
- **FP8 trunk + MXFP4 (`STATE.md`):** `27.16 GiB/rank` base (`28.04 GiB/rank` with `MTP depth=3`), leaving `2,876` (`spec=off`) / `1,432` (`spec=mtp`) FP8 KV pages.
- **DSA attention:** exact dense MQA for `context <= 2048`, sparse `top-2048` above `2048`; always BF16 attention + FP32 accumulation (never FP8 attention).

## 4. Quantization Tiers

- **Routed MoE experts:** OCP `MXFP4` E2M1 + UE8M0 block-32 (`[512, 2048, 384]` U8 `w1`, `[512, 768, 1024]` U8 `w2` per card at `TP=2`).
- **Trunk / `lm_head`:** BF16 or FP8 per-row (`qscale_weight` saves `~2.0 GiB/rank`).
- **KV cache:** `FP8-KV` (with BF16 attention math).

## 5. Speculative Decoding (`MTP depth=3`)

- `mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`: `1.749 GiB` total (`0.875 GiB/card`).
- Matrix drafter: `mtp-depth3` (`magneto`).

## 6. Verification Gates & Recorded Baselines

- **G0-N:** `-Wall -Wextra -Werror` (`0` warnings), `100% PRIV=0, VSP=0, SSP=0`, `global_inv=0`, kernel unit parity vs FP64 CPU ref.
- **G1-N (`nemochonk-tiny`):** `max_abs_diff < 2e-2` BF16, `nonfinite == 0`.
- **G2-N (`magneto` `2× R9700 TP=2`, `engine-parity.yaml` + `STATE.md`):**
  - VRAM `< 29.5 GiB/card`, `0` non-finite outputs, `T=0` `100%` bitwise `spec=off == spec=mtp`
  - BetterBench: `187.5 tok/s` (`82.1 ms` p99)
  - GSM8K: `0.960` @ `191.5 tok/s` (`unanimis ec0862f9`); PM-profile GSM8K: `0.990/0.990` @ `198.2 tok/s` (`7d8ef138`)
- **`KL21` canonical threshold:** `TBD` (no numeric ceiling pinned in repo docs yet).
