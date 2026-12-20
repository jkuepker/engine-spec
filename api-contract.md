# Cross-Engine API & CLI Contract

Every production serving binary (`magneto-serve`, `dynamo-serve`, `stator-serve`) must conform to the shared HTTP and CLI contract below so `lemonADE`, `localeval`, BetterBench, and clients can switch platforms transparently.

## HTTP Endpoints

| Contract | Kind | Required Behavior |
|---|---|---|
| `/v1/models` | `http` | Returns OpenAI-compatible model list JSON including `id` and `max_model_len` (alias `/models` allowed). |
| `/v1/chat/completions` | `http` | Supports streaming SSE and non-streaming OpenAI chat completions, `tool_calls`, `temperature=0` greedy decoding, and `prompt_logprobs` for KL21 gates (alias `/chat/completions` allowed). |
| `/slots` | `http` | Returns active slot allocation, capacity, and KV/context usage summary JSON. |
| `/server_info` | `http` | Returns runtime metadata JSON including engine version, active model, `tp_size` (must match live tensor-parallel degree, e.g., `2` for `TP=2`), spec mode, and max context (alias `/get_server_info` allowed). |
| `/metrics` | `http` | Prometheus text exposition. **Invariant:** omit `vllm:spec_decode_*` series completely when `--spec off`; expose drafted/accepted counters when speculative decoding is enabled. |

## CLI Flags

| Flag | Kind | Required Behavior |
|---|---|---|
| `--spec` | `cli` | Selects speculative decoding mode (`off`, `mtp`, `dflash`, `suffix+mtp`, `suffix+dflash2`, `nax-draft-16`, `dflash-tree`, `solospec` as supported per engine). Must preserve `T=0` output parity vs `--spec off`. |
| `--strict-rows-exact` | `cli` | Enforces deterministic `1-row == R-row` exact attention/GEMV execution paths, disabling fast non-associative batched/A8/MXF4 shortcuts so `spec=off == spec=on` is bitwise exact at `T=0`. |

## Verification Gates (Per Engine Release)

1. Zero compiler warnings (`-Wall -Wextra -Werror` / `-DDYNAMO_WERROR=ON` / `-DSTATOR_WERROR=ON`).
2. Zero register/stack spills on compute kernels (`PRIV=0, VSP=0, SSP=0` on ROCm; `STACK:0 LOCAL:0` on CUDA; prefix check on Metal).
3. Full `ctest` suite passing.
4. `T=0` parity pass (`--spec off == --spec <mode>` under `--strict-rows-exact` across HTTP `/v1/chat/completions`).
5. Quality gate: `KL21` nonfinite count `0` and `GSM8K-25` (or `GSM8K-50`) regression-free.
6. Cooled standalone BetterBench & `localeval speed` numbers recorded with `unanimis` UUID in `engine-parity.yaml`.
