# Contract: Inkling-2-Mini (`inkling-2-mini`)

Canonical cross-engine math, tokenizer, KV layout, quantization, speculative decoding, and verification-gate contract. Every figure below is grounded in live repository sources; fields not pinned in repo docs are marked `TBD`.

**Primary Sources:**
- `dynamo/src/models/inkling2/inkling2_constants.hpp`
- `armature/src/tokenizer/inkling2_specials.hpp`
- `dynamo/scripts/verify_m1_parity.py`
- `magneto/STATE.md` (§2.1 `v0.5.0` / `v0.4.0` baselines)
- `engine-parity.yaml`

---

## 1. Architecture & Geometry (`inkling2_loop`)

| Parameter | Value | Notes |
|---|---:|---|
| `hidden_size` | `2304` | |
| `num_layers` (physical) | `24` | `core_start = 6`, `core_end = 18` (12 core layers) |
| `num_passes` / `num_visits` | `3` / `48` | 6 prelude + 12×3 core + 6 coda |
| Full vs Local attention visits | `8` / `40` | Full layers `{5, 11, 17, 23}`, full visits `{5, 11, 17, 23, 29, 35, 41, 47}` |
| `num_q_heads` / `num_kv_heads` / `head_dim` | `24` / `8` / `128` | GQA ratio `3:1` |
| `d_rel` / `rel_extent` / `sliding_window` | `16` / `1024` / `1024` | `sconv_kernel = 4` (`history = 3`) |
| `attn_res_block_size` | `6` | `max_attn_res_sources = 5` |
| `num_experts` / `top_k_experts` / `intermediate_size` | `128` / `8` / `1152` | `w13` rows `2304` (`[0..1152)=gate`, `[1152..2304)=up`) |
| `vocab_size_real` / `vocab_size_padded` | `200058` / `201024` | |
| `rms_norm_eps` / `src_eps` | `1e-6` / `1e-6` | |
| `qk_l2_clip` / `rel_l2_clip` | `22.627416997969522` (`16√2`) / `8.0` | |
| `mlp_gate_softcap` / `mlp_up_softcap` | `4.0` / `25.0` | `route_scale = 8.0` |
| `final_logit_softcap` | `30.0` | `log_scaling_n_floor = 8192`, `log_scaling_alpha = 0.1` |

## 2. Tokenizer & Control Literals

- **Loader / family:** `tiktoken` (`o200k` pre-tokenizer) in `armature/src/tokenizer/tiktoken_loader.cpp`; literals resolved dynamically from checkpoint vocab.
- **Canonical special IDs** (`0..199997` BPE, `199998..200057` specials):
  - `<|endoftext|>` (PAD): `199999`
  - `<|message_user|>` / `<|message_model|>` / `<|message_system|>` / `<|message_tool|>`: `200000` / `200001` / `200002` / `200003`
  - `<|content_text|>` / `<|content_image|>` / `<|content_thinking|>`: `200004` / `200005` / `200008`
  - `<|content_model_end_sampling|>` (ONLY stop token): `200006`
  - `<|end_message|>` (block delimiter, NOT stop): `200010`
  - `<|content_tool_error|>` / `<|content_xml|>`: `200022` / `200024`
  - `<|content_invoke_tool_json|>` / `<|content_invoke_tool_text|>`: `200049` / `200057`

## 3. KV / State Layout & Prefix Resume

- **Paged full attention:** `8` full visits × `8` KV heads × `128` `head_dim`.
- **Quantized KV anchor protection:** `kSinkAnchorTokens = 4` (`[0..4)` kept BF16), `kHotTailTokens = 64` (recent 64 tokens kept BF16 before slab flush).
- **Prefix resume backoff:** `kMinPrefillPassRows = 17`, `kMaxResumeBackoff = 16`.
- **Snapshot codec:** `kSnapshotLayoutVersion = 1` (sectioned SWA/CONV/DSPK/HOTB payload; salted into build fingerprint alongside `model_family` and `format_version`).

## 4. Quantization Tiers

- **`.dynamo` bundle tiers (`WeightTier`):**
  - `Native (0)`: NVFP4 layers `0..19` + MXFP8 layers `20..23` + BF16 dense/unembed
  - `P12 (1)`: P12 (12.016 bpw) on `in_proj`/`wo`/unembed/ctrl + FP8 HeadScreen
  - `FP8Attn (2)`: per-row FP8 main attn/unembed, P12 ctrl
  - `Turbo (3)` (`turbo-v5`): AWQ+GPTQ NVFP4 main attn + per-row FP8 sensitive/head/ctrl
  - `EXL3 (4)`: EXL3 2.5 bpw `mcg` trellis MoE experts + per-row FP8 dense/unembed
- **FITQ tiers (on `magneto`):** `FITQ-2.89bpw`, `FITQ-4.70bpw`
- **Engine matrix (`engine-parity.yaml`):** `magneto` (supported), `dynamo` (supported), `stator` (supported: `NVFP4`, `FP8`).

## 5. Speculative Decoding (`DSpark` / `DFlash2`)

- **Built-in `DSpark` (`MTP7`):** `3` layers, `intermediate = 9216`, `block_size = 8` (`max_draft = 7`), `markov_rank = 256` (`top_k = 64`), `rope_theta = 1e6`, `local_window = 1024` (layers `0` and `2` local, layer `1` unbounded), `tap_visits = {5, 23, 41, 48}`.
- **External drafters:** `dflash2-nvfp4-qat`, `dflash2-6.00bpw` (`magneto`); `dflash2`, `dspark` (`dynamo`); `dflash` (`stator`).
- **Draft weight tiers:** `BF16 (532.8 MB)`, `FP8 (271.7 MB)`, `NVFP4_Sidecar (154.5 MB body + 259.4 MB draft lm_head)`.

## 6. Verification Gates & Recorded Baselines

- **Gate `g2` (oracle W4A16, `verify_golden.py`):** short KL21 `<= 4.0e-3` (misses `<= 1`, top-1 `>= 97%`), long KL21 `<= 6.0e-3` (misses `<= 2`, top-1 `>= 97%`).
- **Gate `g3` (vLLM W4A4, `verify_golden.py`):** short KL21 `<= 1.05e-2` (`<= 1` miss), long `<= 1.65e-2` (`<= 2` misses), 4k `<= 1.40e-2` (`<= 9` misses).
- **`dynamo` v0.18.0 baselines (`verify_m1_parity.py`):**
  - `turbo-v5`: `mean_kl21 = 0.008687` (`0/364` confident misses)
  - `p12`: `mean_kl21 = 0.006295` (`top1 = 97.68%`, `0/364` misses)
  - `exl3`: `mean_kl21 = 0.053865`
- **Test-1m attention gate (`verify_m1_parity.py`):** BF16 cos `>= 0.999995`, WHT-Q4 cos `>= 0.9985`, `0` nonfinite.
- **`T=0` parity:** `100%` exact `--spec off == --spec <mode>` (`9/9` across 3 tiers × 3 prompts in `verify_m1_parity.py`).
- **GSM8K-25 baseline (`magneto`, `2x EP=2 FITQ 2.89bpw`):** `0.960` @ `275.0 tok/s`. `dynamo` / `stator` BetterBench & GSM8K entries: `TBD` in `engine-parity.yaml`.
