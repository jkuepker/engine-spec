#!/usr/bin/env python3
"""Run golden-prompts.jsonl (suite=t0_parity) to verify exact T=0 parity across endpoints or snapshots.

Pure Python 3.9+ stdlib (no third-party dependencies).
Modes:
  - Live comparison:     --baseline-url U1 --candidate-url U2
  - Dump baseline:       --url U1 --dump-baseline baseline.json
  - Live vs snapshot:    --baseline-file baseline.json --candidate-url U2
  - Offline comparison:  --baseline-file baseline.json --candidate-file candidate.json

Exit codes: 0 all match (and non-empty), 1 divergence or empty output, 2 usage/transport error.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_PROMPTS_FILE = Path(__file__).resolve().parent.parent / "golden-prompts.jsonl"


def load_t0_prompts(path: Path) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("suite") == "t0_parity":
            if "id" not in obj or "prompt" not in obj:
                raise ValueError(f"{path}:{lineno}: t0_parity entry missing 'id' or 'prompt'")
            prompts.append(obj)
    if not prompts:
        raise ValueError(f"{path}: no entries with suite == 't0_parity'")
    return prompts


def _post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_endpoint(base_url: str, endpoint: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1") and endpoint.startswith("/v1/"):
        return root + endpoint[3:]
    return root + endpoint


def capture_outputs(
    base_url: str,
    prompts: List[Dict[str, Any]],
    model: str,
    max_tokens_override: Optional[int],
    timeout: float,
    spec_label: Optional[str] = None,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for item in prompts:
        endpoint = item.get("endpoint", "/v1/chat/completions")
        max_tokens = max_tokens_override if max_tokens_override is not None else int(item.get("max_tokens", 128))
        temperature = float(item.get("temperature", 0.0))
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        url = _resolve_endpoint(base_url, endpoint)
        body = _post_json(url, payload, timeout)
        choices = body.get("choices") or [{}]
        choice = choices[0]
        msg = choice.get("message") or {}
        text = msg.get("content") if msg.get("content") is not None else (choice.get("text") or "")
        records.append(
            {
                "id": item["id"],
                "text": text,
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "token_ids": choice.get("token_ids"),
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
            }
        )
    return {
        "runner": "t0_parity_snapshot",
        "url": base_url,
        "model": model,
        "spec": spec_label,
        "records": records,
    }


def _first_diff_index(a: Any, b: Any) -> Optional[int]:
    if a == b:
        return None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def compare_snapshots(base: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    base_recs = base.get("records")
    cand_recs = cand.get("records")
    if not isinstance(base_recs, list) or not isinstance(cand_recs, list):
        raise ValueError("Snapshot JSON missing 'records' list")

    base_map = {r["id"]: r for r in base_recs}
    cand_map = {r["id"]: r for r in cand_recs}
    all_ids = list(dict.fromkeys([r["id"] for r in base_recs] + [r["id"] for r in cand_recs]))

    details: List[Dict[str, Any]] = []
    matched = 0
    for pid in all_ids:
        b = base_map.get(pid)
        c = cand_map.get(pid)
        if b is None or c is None:
            details.append({"id": pid, "match": False, "reason": "missing_record"})
            continue
        empty = not b.get("text") and not b.get("reasoning") and not b.get("tool_calls")
        b_reason = b.get("reasoning") or ""
        c_reason = c.get("reasoning") or ""
        b_tools = b.get("tool_calls") or []
        c_tools = c.get("tool_calls") or []
        fields_equal = (
            b.get("text") == c.get("text")
            and b_reason == c_reason
            and b_tools == c_tools
            and b.get("token_ids") == c.get("token_ids")
            and b.get("finish_reason") == c.get("finish_reason")
            and b.get("completion_tokens") == c.get("completion_tokens")
        )
        if fields_equal and not empty:
            matched += 1
            details.append({"id": pid, "match": True})
            continue

        item: Dict[str, Any] = {"id": pid, "match": False}
        if empty and fields_equal:
            item["reason"] = "empty_output"
        else:
            item["reason"] = "divergence"
            if b.get("text") != c.get("text"):
                bt = b.get("text") or ""
                ct = c.get("text") or ""
                idx = _first_diff_index(bt, ct)
                item["first_diff_char"] = idx
                item["baseline_excerpt"] = bt[max(0, (idx or 0) - 16) : (idx or 0) + 32]
                item["candidate_excerpt"] = ct[max(0, (idx or 0) - 16) : (idx or 0) + 32]
            btoks = b.get("token_ids")
            ctoks = c.get("token_ids")
            if isinstance(btoks, list) and isinstance(ctoks, list) and btoks != ctoks:
                tidx = _first_diff_index(btoks, ctoks)
                item["first_diff_token"] = tidx
                item["baseline_token"] = btoks[tidx] if tidx is not None and tidx < len(btoks) else None
                item["candidate_token"] = ctoks[tidx] if tidx is not None and tidx < len(ctoks) else None
            if b.get("finish_reason") != c.get("finish_reason"):
                item["finish_reason_diff"] = [b.get("finish_reason"), c.get("finish_reason")]
            if b.get("completion_tokens") != c.get("completion_tokens"):
                item["completion_tokens_diff"] = [b.get("completion_tokens"), c.get("completion_tokens")]
            if b_reason != c_reason:
                item["reasoning_diff_char"] = _first_diff_index(b_reason, c_reason)
            if b_tools != c_tools:
                item["tool_calls_diff"] = True
        details.append(item)

    total = len(all_ids)
    passed = total > 0 and matched == total
    return {
        "runner": "t0_parity",
        "passed": passed,
        "matched": matched,
        "total": total,
        "baseline_spec": base.get("spec"),
        "candidate_spec": cand.get("spec"),
        "results": details,
    }


def _write_json(path: Optional[str], obj: Dict[str, Any]) -> None:
    text = json.dumps(obj, indent=2)
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts-file", default=str(DEFAULT_PROMPTS_FILE))
    p.add_argument("--model", default="default")
    p.add_argument("--spec", default=None, help="Label for --url / --candidate-url (e.g. off, dflash2)")
    p.add_argument("--baseline-spec", default=None, help="Label for --baseline-url")
    p.add_argument("--url", default=None, help="Server URL for --dump-baseline")
    p.add_argument("--dump-baseline", default=None, help="Capture snapshot from --url and write JSON here")
    p.add_argument("--baseline-url", default=None)
    p.add_argument("--candidate-url", default=None)
    p.add_argument("--baseline-file", default=None)
    p.add_argument("--candidate-file", default=None)
    p.add_argument("--max-tokens", type=int, default=None)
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
            prompts = load_t0_prompts(Path(args.prompts_file))
            snap = capture_outputs(args.url, prompts, args.model, args.max_tokens, args.timeout, args.spec)
            _write_json(args.dump_baseline, snap)
            print(json.dumps({"runner": "t0_parity", "mode": "dump", "count": len(snap["records"]), "out": args.dump_baseline}))
            return 0

        if args.baseline_file:
            base = json.loads(Path(args.baseline_file).read_text(encoding="utf-8"))
        elif args.baseline_url:
            prompts = load_t0_prompts(Path(args.prompts_file))
            base = capture_outputs(args.baseline_url, prompts, args.model, args.max_tokens, args.timeout, args.baseline_spec)
        else:
            print("error: provide --baseline-url or --baseline-file (or --url + --dump-baseline)", file=sys.stderr)
            return 2

        if args.candidate_file:
            cand = json.loads(Path(args.candidate_file).read_text(encoding="utf-8"))
        elif args.candidate_url:
            prompts = load_t0_prompts(Path(args.prompts_file))
            cand = capture_outputs(args.candidate_url, prompts, args.model, args.max_tokens, args.timeout, args.spec)
        else:
            print("error: provide --candidate-url or --candidate-file", file=sys.stderr)
            return 2

        report = compare_snapshots(base, cand)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _write_json(args.json_out, report)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
