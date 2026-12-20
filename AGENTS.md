# AGENTS.md — `engine-spec`

Canonical cross-engine contract repository coordinating **`magneto`** (AMD 2× R9700 / HIP), **`dynamo`** (Apple Silicon / Metal+NAX), and **`stator`** (NVIDIA 2× GB10 / CUDA+RoCEv2) inside **`lemonADE`**.

## Purpose

- Maintain a single machine-readable parity matrix (`engine-parity.yaml`) covering supported model families, quantization tiers, speculative drafters, benchmark gates (BetterBench / GSM8K), blockers, HTTP/CLI contract compliance, and cross-platform shared lessons (including **"Do Not Retry"** losers).
- Provide a single shared API/CLI contract (`api-contract.md`) and golden reference prompt checklist (`golden-prompts.jsonl`).
- Never store weights, build artifacts, secrets, or tokens in this repository.

## Rules for `@engine-pm` & Platform Leads

1. **Read-only monitoring by default:** `@engine-pm` inspects `parity.snapshot`, recent commits, and `STATE.md` headers from `magneto`, `dynamo`, and `stator` (locally on `endor` or from shallow read-only mirrors on `bespin`).
2. **Propose, never silently force-push:** Matrix updates produced by nightly sync routines are surfaced as diffs/artifacts or applied via validated `parity.update_cell` calls.
3. **Never run unqueued GPU jobs:** Any build, test, or benchmark targeting `tatooine`, `spark1`, `spark2`, or `endor` must go through `fleetq`.
4. **Honest baseline parity:** Every `last_verified_commit` must reference the exact repo HEAD commit SHA whose verification gate produced the listed BetterBench / GSM8K / `T=0` results. When a repo advances past `last_verified_commit`, the deterministic scanner flags `stale_matrix` drift until re-verified.
5. **Cross-engine lesson sharing:** When an optimization wins or decisively fails across a gate (`KL21`, `T=0`, BetterBench, register spill), record it in `shared_lessons` with its `unanimis_id` and `do_not_retry: true` if discarded so peer engines do not repeat dead ends.
6. **Porting via Bridge Dispatch:** Code ports from a source engine gap execute on `endor` inside isolated `.worktrees/<task>/` worktrees via `portfolio.dispatch`, carrying the source engine's reference commits, target engine `AGENTS.md`/`STATE.md`, and `api-contract.md`.
