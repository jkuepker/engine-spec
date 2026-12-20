#!/usr/bin/env python3
"""KL21 divergence and nonfinite gate over sparse top-K prompt_logprobs.

Exact mathematical parity with `dynamo/tools/eval/verify_golden.py::compare_topk_to_topk_dict`
and `localeval/accuracy.py::row_kl`, implemented in pure Python 3.9+ stdlib (no numpy needed).

Modes:
  - Dump reference logprobs:  --url U --model M --dump-baseline ref.json
  - Live comparison:          --baseline-url U1 --candidate-url U2 --model M
  - Live vs saved reference:  --baseline-file ref.json --candidate-url U2 --model M
  - Offline comparison:       --baseline-file ref.json --candidate-file cand.json

Exit codes: 0 pass, 1 gate failure (nonfinite > 0 or mean_kl21 > max_kl or misses > max), 2 usage/transport error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CONFIDENT_MARGIN = 0.5
EPS = 1e-12
DEFAULT_MAX_KL21 = 0.213097  # Matches dynamo/scripts/p6_parity_35b.sh G2_MAX_KL


def _post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_row(raw_row: Any) -> Optional[Dict[int, float]]:
    """Normalize a single prompt_logprobs entry into {token_id: logprob} (None for skipped BOS)."""
    if raw_row is None:
        return None
    if not isinstance(raw_row, dict):
        raise ValueError(f"Expected dict or null in prompt_logprobs row, got {type(raw_row).__name__}")
    out: Dict[int, float] = {}
    for k, v in raw_row.items():
        tid = int(k)
        if isinstance(v, dict):
            raw_lp = v.get("logprob")
            lp = math.nan if raw_lp is None else float(raw_lp)
        elif v is None:
            lp = math.nan
        else:
            lp = float(v)
        out[tid] = lp
    return out


def _extract_prompt_logprobs(body: Dict[str, Any]) -> List[Optional[Dict[int, float]]]:
    choices = body.get("choices") or []
    if not choices:
        raise ValueError("Response missing `choices`")
    c0 = choices[0]
    raw_rows = c0.get("prompt_logprobs")
    if raw_rows is None:
        raw_rows = body.get("prompt_logprobs")
    if raw_rows is None:
        raise ValueError("Response missing `prompt_logprobs` in choices[0] or top-level body")
    return [_normalize_row(r) for r in raw_rows]


def _load_prompts(prompts_file: Optional[str], prompts: Optional[List[str]]) -> List[Dict[str, Any]]:
    if prompts:
        return [{"id": f"p{i}", "prompt": p} for i, p in enumerate(prompts)]
    if not prompts_file:
        default_file = Path(__file__).resolve().parent.parent / "golden-prompts.jsonl"
        prompts_file = str(default_file)
    path = Path(prompts_file)
    items: List[Dict[str, Any]] = []
    if path.suffix == ".jsonl":
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "prompt" in obj:
                items.append({"id": obj.get("id", f"p{len(items)}"), "prompt": obj["prompt"]})
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        for i, obj in enumerate(data):
            if isinstance(obj, str):
                items.append({"id": f"p{i}", "prompt": obj})
            elif isinstance(obj, dict) and "prompt" in obj:
                items.append({"id": obj.get("id", f"p{i}"), "prompt": obj["prompt"]})
    if not items:
        raise ValueError(f"No prompts loaded from {path}")
    return items


def capture_logprobs(
    base_url: str,
    model: str,
    prompts: List[Dict[str, Any]],
    top_k: int,
    timeout: float,
) -> Dict[str, Any]:
    root = base_url.rstrip("/")
    endpoint = f"{root}/completions" if root.endswith("/v1") else f"{root}/v1/completions"
    records: List[Dict[str, Any]] = []
    for item in prompts:
        payload = {
            "model": model,
            "prompt": item["prompt"],
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": top_k,
            "stream": False,
        }
        body = _post_json(endpoint, payload, timeout)
        rows = _extract_prompt_logprobs(body)
        serialized_rows = [
            None if r is None else {str(tid): lp for tid, lp in r.items()}
            for r in rows
        ]
        records.append({"id": item["id"], "rows": serialized_rows})
    return {"runner": "kl21_snapshot", "url": base_url, "model": model, "top_k": top_k, "records": records}


def _is_confident(probs: List[float]) -> bool:
    if not probs:
        return False
    if len(probs) == 1:
        return probs[0] >= CONFIDENT_MARGIN
    top2 = sorted(probs, reverse=True)[:2]
    return (top2[0] - top2[1]) >= CONFIDENT_MARGIN


def _safe_exp(lp: float) -> Optional[float]:
    if not math.isfinite(lp):
        return None
    try:
        val = math.exp(lp)
    except OverflowError:
        return None
    return val if math.isfinite(val) else None


def row_kl21(
    ref_entries: Dict[int, float],
    cand_entries: Dict[int, float],
    top_k: int = 20,
) -> Dict[str, Any]:
    """Compare one sparse top-K reference row against candidate top-K logprob dict."""
    if not ref_entries:
        raise ValueError("Reference logprob row is empty")
    for lp in ref_entries.values():
        if not math.isfinite(lp):
            raise ValueError(f"Reference logprob row contains nonfinite value: {lp!r}")

    ref_sorted = sorted(ref_entries.items(), key=lambda t: (-t[1], t[0]))[:top_k]
    ref_ids = [t for t, _ in ref_sorted]
    ref_lps = [lp for _, lp in ref_sorted]
    ref_top = ref_ids[0]
    p_raw: List[float] = []
    for lp in ref_lps:
        pv = _safe_exp(lp)
        if pv is None:
            raise ValueError(f"Reference logprob overflowed exp(): {lp!r}")
        p_raw.append(pv)
    confident = _is_confident(p_raw)

    if not cand_entries or not all(math.isfinite(v) for v in cand_entries.values()):
        return {
            "nonfinite": True,
            "kl21": math.inf,
            "top1": False,
            "confident": confident,
            "confident_miss": confident,
            "missing_tokens": len(ref_ids),
        }

    cand_sorted = sorted(cand_entries.items(), key=lambda t: (-t[1], t[0]))
    cand_probs: Dict[int, float] = {}
    for tid, lp in cand_sorted:
        qv = _safe_exp(lp)
        if qv is None:
            return {
                "nonfinite": True,
                "kl21": math.inf,
                "top1": False,
                "confident": confident,
                "confident_miss": confident,
                "missing_tokens": len(ref_ids),
            }
        cand_probs[tid] = qv
    cand_top = cand_sorted[:top_k]
    t_k = cand_probs[cand_top[-1][0]] if cand_top else 0.0
    unaccounted = max(1.0 - sum(cand_probs.values()), 0.0)
    missing = [tid for tid in ref_ids if tid not in cand_probs]
    share = min(t_k, unaccounted / (len(missing) + 1))

    q_list = [cand_probs[tid] if tid in cand_probs else share for tid in ref_ids]
    q_tail = 1.0 - sum(q_list)
    p_tail = 1.0 - sum(p_raw)

    p_vec = [max(x, EPS) for x in p_raw] + [max(p_tail, EPS)]
    q_vec = [max(x, EPS) for x in q_list] + [max(q_tail, EPS)]
    p_sum = sum(p_vec)
    q_sum = sum(q_vec)
    p_vec = [x / p_sum for x in p_vec]
    q_vec = [x / q_sum for x in q_vec]
    kl21 = max(0.0, sum(p * math.log(p / q) for p, q in zip(p_vec, q_vec)))

    top1 = cand_sorted[0][0] == ref_top
    return {
        "nonfinite": False,
        "kl21": kl21,
        "top1": top1,
        "confident": confident,
        "confident_miss": confident and not top1,
        "missing_tokens": len(missing),
    }


def _parse_snapshot_records(obj: Dict[str, Any]) -> Dict[str, List[Optional[Dict[int, float]]]]:
    recs = obj.get("records")
    if not isinstance(recs, list):
        raise ValueError("Logprob JSON missing 'records' list")
    out: Dict[str, List[Optional[Dict[int, float]]]] = {}
    for rec in recs:
        pid = str(rec["id"])
        raw_rows = rec.get("rows")
        if raw_rows is None:
            raw_rows = rec.get("prompt_logprobs")
        if not isinstance(raw_rows, list):
            raise ValueError(f"Record {pid!r} missing 'rows' or 'prompt_logprobs' list")
        out[pid] = [_normalize_row(r) for r in raw_rows]
    return out


def evaluate_kl21(
    base_obj: Dict[str, Any],
    cand_obj: Dict[str, Any],
    top_k: int = 20,
    max_kl: float = DEFAULT_MAX_KL21,
    max_confident_misses: Optional[int] = None,
) -> Dict[str, Any]:
    base_map = _parse_snapshot_records(base_obj)
    cand_map = _parse_snapshot_records(cand_obj)

    n = 0
    top1_hits = 0
    kl_sum = 0.0
    kl_max = 0.0
    nonfinite_count = 0
    confident_count = 0
    confident_misses = 0
    per_prompt: List[Dict[str, Any]] = []
    structural_errors: List[str] = []

    for pid, ref_rows in base_map.items():
        cand_rows = cand_map.get(pid)
        if cand_rows is None:
            structural_errors.append(f"missing candidate record {pid!r}")
            continue
        if len(ref_rows) != len(cand_rows):
            structural_errors.append(f"row count mismatch for {pid!r}: {len(ref_rows)} vs {len(cand_rows)}")
            continue
        p_n = 0
        p_kl = 0.0
        p_nf = 0
        p_t1 = 0
        p_cm = 0
        for r_idx, (ref_r, cand_r) in enumerate(zip(ref_rows, cand_rows)):
            if ref_r is None:
                continue
            if cand_r is None:
                p_n += 1
                n += 1
                p_nf += 1
                nonfinite_count += 1
                continue
            try:
                stat = row_kl21(ref_r, cand_r, top_k=top_k)
            except ValueError as exc:
                structural_errors.append(f"{pid}[{r_idx}]: {exc}")
                p_n += 1
                n += 1
                p_nf += 1
                nonfinite_count += 1
                continue
            p_n += 1
            n += 1
            if stat["nonfinite"]:
                p_nf += 1
                nonfinite_count += 1
            else:
                p_kl += stat["kl21"]
                kl_sum += stat["kl21"]
                kl_max = max(kl_max, stat["kl21"])
            if stat["top1"]:
                p_t1 += 1
                top1_hits += 1
            if stat["confident"]:
                confident_count += 1
                if stat["confident_miss"]:
                    p_cm += 1
                    confident_misses += 1
        per_prompt.append(
            {
                "id": pid,
                "n": p_n,
                "mean_kl21": (p_kl / max(p_n - p_nf, 1)) if (p_n - p_nf) > 0 else None,
                "top1_pct": 100.0 * p_t1 / max(p_n, 1),
                "nonfinite": p_nf,
                "confident_misses": p_cm,
            }
        )

    finite_n = n - nonfinite_count
    mean_kl21 = (kl_sum / finite_n) if finite_n > 0 else (math.inf if nonfinite_count > 0 else 0.0)
    top1_pct = 100.0 * top1_hits / max(n, 1)

    failures: List[str] = list(structural_errors)
    if n == 0:
        failures.append("zero positions compared")
    if nonfinite_count > 0:
        failures.append(f"nonfinite_count={nonfinite_count} > 0")
    if math.isfinite(mean_kl21) and mean_kl21 > max_kl:
        failures.append(f"mean_kl21={mean_kl21:.6f} > max_kl={max_kl:.6f}")
    elif not math.isfinite(mean_kl21):
        failures.append("mean_kl21 is nonfinite")
    if max_confident_misses is not None and confident_misses > max_confident_misses:
        failures.append(f"confident_misses={confident_misses} > max={max_confident_misses}")

    return {
        "runner": "kl21_gate",
        "passed": not failures,
        "n": n,
        "top_k": top_k,
        "max_kl": max_kl,
        "mean_kl21": mean_kl21 if math.isfinite(mean_kl21) else None,
        "max_kl21": kl_max if math.isfinite(kl_max) else None,
        "top1_pct": top1_pct,
        "nonfinite_count": nonfinite_count,
        "confident_count": confident_count,
        "confident_misses": confident_misses,
        "failures": failures,
        "per_prompt": per_prompt,
    }


def _write_json(path: Optional[str], obj: Dict[str, Any]) -> None:
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _load_json_allow_nan(path: str) -> Dict[str, Any]:
    # Python's json.loads parses NaN/Infinity by default so nonfinite tests work cleanly.
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=None, help="Endpoint URL for --dump-baseline")
    p.add_argument("--dump-baseline", default=None, help="Write captured prompt_logprobs snapshot JSON")
    p.add_argument("--baseline-url", default=None)
    p.add_argument("--candidate-url", default=None)
    p.add_argument("--baseline-file", default=None)
    p.add_argument("--candidate-file", default=None)
    p.add_argument("--model", default="default")
    p.add_argument("--prompts-file", default=None)
    p.add_argument("--prompt", action="append", default=None, help="Inline prompt (repeatable)")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL21)
    p.add_argument("--max-confident-misses", type=int, default=None)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--json-out", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.dump_baseline:
            if not args.url:
                print("error: --dump-baseline requires --url", file=sys.stderr)
                return 2
            prompts = _load_prompts(args.prompts_file, args.prompt)
            snap = capture_logprobs(args.url, args.model, prompts, args.top_k, args.timeout)
            _write_json(args.dump_baseline, snap)
            print(json.dumps({"runner": "kl21_gate", "mode": "dump", "count": len(snap["records"]), "out": args.dump_baseline}))
            return 0

        if args.baseline_file:
            base = _load_json_allow_nan(args.baseline_file)
        elif args.baseline_url:
            prompts = _load_prompts(args.prompts_file, args.prompt)
            base = capture_logprobs(args.baseline_url, args.model, prompts, args.top_k, args.timeout)
        else:
            print("error: provide --baseline-url or --baseline-file", file=sys.stderr)
            return 2

        if args.candidate_file:
            cand = _load_json_allow_nan(args.candidate_file)
        elif args.candidate_url:
            prompts = _load_prompts(args.prompts_file, args.prompt)
            cand = capture_logprobs(args.candidate_url, args.model, prompts, args.top_k, args.timeout)
        else:
            print("error: provide --candidate-url or --candidate-file", file=sys.stderr)
            return 2

        report = evaluate_kl21(
            base,
            cand,
            top_k=args.top_k,
            max_kl=args.max_kl,
            max_confident_misses=args.max_confident_misses,
        )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _write_json(args.json_out, report)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
