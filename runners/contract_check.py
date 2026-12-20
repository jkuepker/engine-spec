#!/usr/bin/env python3
"""Validate a live OpenAI/Prometheus serving endpoint against api-contract.md.

Pure Python 3.9+ stdlib (no third-party dependencies).
Checks:
  - GET /health -> HTTP 200
  - GET /v1/models -> JSON list containing entries with `id` and positive int `max_model_len`
  - GET /server_info -> JSON metadata with `tp_size` (and optional --expect-tp-size)
  - GET /slots -> HTTP 200 valid JSON summary (list or dict)
  - GET /metrics -> Prometheus text exposition; strictly omits `vllm:spec_decode_*` when spec is "off"
    and requires spec decode counters when spec != "off"
  - POST /v1/chat/completions -> non-streaming (temperature=0), streaming SSE (`data: [DONE]`),
    and `enable_thinking=false` (verifies `reasoning_tokens == 0` and no reasoning_content when present)

Exit codes: 0 pass, 1 contract failure, 2 usage/transport error.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _http_get(url: str, timeout: float) -> Tuple[int, str, Dict[str, str]]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, resp.read().decode("utf-8", errors="replace"), headers


def _http_post_raw(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, str, Dict[str, str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, resp.read().decode("utf-8", errors="replace"), headers


def _parse_prometheus(text: str) -> Tuple[Dict[str, float], List[str]]:
    values: Dict[str, float] = {}
    spec_lines: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            # Catch leaked `# HELP vllm:spec_decode_*` / `# TYPE vllm:spec_decode_*` too.
            parts = line.split()
            if len(parts) >= 3 and parts[2].startswith("vllm:spec_decode_"):
                spec_lines.append(line)
            continue
        name_part, sep, val_part = line.rpartition(" ")
        if not sep:
            continue
        name = name_part.split("{", 1)[0].strip()
        if name.startswith("vllm:spec_decode_"):
            spec_lines.append(line)
        try:
            values[name] = values.get(name, 0.0) + float(val_part)
        except ValueError:
            continue
    return values, spec_lines


def _infer_spec_method(server_info: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(server_info, dict):
        return None
    for key in ("spec_method", "spec_mode", "spec"):
        val = server_info.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    if "spec_enabled" in server_info and isinstance(server_info["spec_enabled"], bool):
        return "on" if server_info["spec_enabled"] else "off"
    return None


def _check_result(name: str, ok: bool, detail: str, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"check": name, "ok": ok, "detail": detail}
    if data is not None:
        out["data"] = data
    return out


def run_contract_check(
    base_url: str,
    model: Optional[str] = None,
    spec_method: Optional[str] = None,
    expect_tp_size: Optional[int] = None,
    require_draft_tokens: bool = False,
    max_tokens: int = 32,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    checks: List[Dict[str, Any]] = []
    server_info_obj: Optional[Dict[str, Any]] = None
    active_model = model

    # 1. GET /health
    try:
        status, body, _ = _http_get(f"{root}/health", timeout)
        ok = status == 200
        checks.append(_check_result("health", ok, f"HTTP {status}", {"status": status, "body": body[:200]}))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        checks.append(_check_result("health", False, f"request error: {exc}"))

    # 2. GET /v1/models
    try:
        status, body, _ = _http_get(f"{root}/v1/models", timeout)
        if status != 200:
            checks.append(_check_result("models", False, f"HTTP {status}"))
        else:
            obj = json.loads(body)
            data = obj.get("data")
            if not isinstance(data, list) or not data:
                checks.append(_check_result("models", False, "missing or empty `data` list"))
            else:
                first = data[0]
                mid = first.get("id")
                mml = first.get("max_model_len")
                ok = (
                    isinstance(mid, str)
                    and bool(mid)
                    and isinstance(mml, int)
                    and not isinstance(mml, bool)
                    and mml > 0
                )
                if active_model is None and isinstance(mid, str) and mid:
                    active_model = mid
                checks.append(
                    _check_result(
                        "models",
                        ok,
                        f"id={mid!r} max_model_len={mml!r}",
                        {"id": mid, "max_model_len": mml, "count": len(data)},
                    )
                )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, AttributeError) as exc:
        checks.append(_check_result("models", False, f"error: {exc}"))

    # 3. GET /server_info
    try:
        status, body, _ = _http_get(f"{root}/server_info", timeout)
        if status != 200:
            checks.append(_check_result("server_info", False, f"HTTP {status}"))
        else:
            obj = json.loads(body)
            if not isinstance(obj, dict):
                checks.append(_check_result("server_info", False, "expected JSON object"))
            else:
                server_info_obj = obj
                problems: List[str] = []
                tp = obj.get("tp_size")
                if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
                    problems.append(f"invalid or missing tp_size={tp!r}")
                elif expect_tp_size is not None and tp != expect_tp_size:
                    problems.append(f"tp_size={tp} != expected {expect_tp_size}")
                inferred_spec = _infer_spec_method(obj)
                checks.append(
                    _check_result(
                        "server_info",
                        not problems,
                        "; ".join(problems) if problems else f"tp_size={tp} spec={inferred_spec!r}",
                        {"tp_size": tp, "spec_method": inferred_spec},
                    )
                )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        checks.append(_check_result("server_info", False, f"error: {exc}"))

    # 4. GET /slots
    try:
        status, body, _ = _http_get(f"{root}/slots", timeout)
        if status != 200:
            checks.append(_check_result("slots", False, f"HTTP {status}"))
        else:
            obj = json.loads(body)
            ok = isinstance(obj, (list, dict))
            detail = f"type={type(obj).__name__}" + (f" len={len(obj)}" if isinstance(obj, (list, dict)) else "")
            checks.append(_check_result("slots", ok, detail))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        checks.append(_check_result("slots", False, f"error: {exc}"))

    chat_model = active_model or "default"

    # 5. POST /v1/chat/completions (non-streaming, temperature=0)
    try:
        payload = {
            "model": chat_model,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        status, body, _ = _http_post_raw(f"{root}/v1/chat/completions", payload, timeout)
        if status != 200:
            checks.append(_check_result("chat_nonstream", False, f"HTTP {status}"))
        else:
            obj = json.loads(body)
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                checks.append(_check_result("chat_nonstream", False, "missing `choices`"))
            else:
                msg = choices[0].get("message") or {}
                has_content = isinstance(msg.get("content"), str)
                has_usage = isinstance(obj.get("usage"), dict)
                ok = has_content and has_usage
                checks.append(
                    _check_result(
                        "chat_nonstream",
                        ok,
                        f"finish={choices[0].get('finish_reason')!r} has_usage={has_usage}",
                    )
                )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, AttributeError) as exc:
        checks.append(_check_result("chat_nonstream", False, f"error: {exc}"))

    # 6. POST /v1/chat/completions (streaming SSE, temperature=0)
    try:
        payload = {
            "model": chat_model,
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
        }
        status, body, headers = _http_post_raw(f"{root}/v1/chat/completions", payload, timeout)
        ctype = headers.get("content-type", "")
        if status != 200:
            checks.append(_check_result("chat_stream_sse", False, f"HTTP {status}"))
        else:
            saw_done = False
            json_chunks = 0
            bad_chunks = 0
            for raw in body.splitlines():
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    saw_done = True
                    continue
                try:
                    chunk = json.loads(data)
                    if isinstance(chunk, dict) and isinstance(chunk.get("choices"), list):
                        json_chunks += 1
                    else:
                        bad_chunks += 1
                except json.JSONDecodeError:
                    bad_chunks += 1
            problems = []
            if "text/event-stream" not in ctype:
                problems.append(f"content-type={ctype!r} (expected text/event-stream)")
            if json_chunks == 0:
                problems.append("no valid SSE JSON chunks")
            if not saw_done:
                problems.append("missing `data: [DONE]` terminator")
            if bad_chunks > 0:
                problems.append(f"{bad_chunks} malformed SSE chunk(s)")
            checks.append(
                _check_result(
                    "chat_stream_sse",
                    not problems,
                    "; ".join(problems) if problems else f"chunks={json_chunks} done=True",
                    {"chunks": json_chunks, "saw_done": saw_done, "bad_chunks": bad_chunks},
                )
            )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        checks.append(_check_result("chat_stream_sse", False, f"error: {exc}"))

    # 7. POST /v1/chat/completions (enable_thinking=false)
    try:
        payload = {
            "model": chat_model,
            "messages": [{"role": "user", "content": "What is 2 + 2? Answer with just the digit."}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        status, body, _ = _http_post_raw(f"{root}/v1/chat/completions", payload, timeout)
        if status != 200:
            checks.append(_check_result("enable_thinking_false", False, f"HTTP {status}"))
        else:
            obj = json.loads(body)
            choices = obj.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            details = (obj.get("usage") or {}).get("completion_tokens_details") or {}
            rtok = details.get("reasoning_tokens")
            problems = []
            if not choices:
                problems.append("missing choices")
            if isinstance(rtok, int) and rtok > 0:
                problems.append(f"reasoning_tokens={rtok} > 0")
            if isinstance(reasoning, str) and reasoning.strip():
                problems.append("non-empty reasoning_content returned")
            checks.append(
                _check_result(
                    "enable_thinking_false",
                    not problems,
                    "; ".join(problems) if problems else f"reasoning_tokens={rtok!r}",
                    {"reasoning_tokens": rtok, "content_preview": str(msg.get("content") or "")[:80]},
                )
            )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, AttributeError) as exc:
        checks.append(_check_result("enable_thinking_false", False, f"error: {exc}"))

    # 8. GET /metrics (checked after chat requests so spec counters can increment)
    effective_spec = (spec_method or _infer_spec_method(server_info_obj) or "off").strip().lower()
    try:
        status, body, _ = _http_get(f"{root}/metrics", timeout)
        if status != 200:
            checks.append(_check_result("metrics", False, f"HTTP {status}"))
        else:
            metrics, spec_lines = _parse_prometheus(body)
            problems = []
            if effective_spec == "off":
                if spec_lines:
                    problems.append(
                        f"spec_method=off leaked {len(spec_lines)} vllm:spec_decode_* line(s): {spec_lines[0]}"
                    )
            else:
                required = (
                    "vllm:spec_decode_num_drafts_total",
                    "vllm:spec_decode_num_draft_tokens_total",
                    "vllm:spec_decode_num_accepted_tokens_total",
                )
                missing = [k for k in required if k not in metrics]
                if missing:
                    problems.append(f"spec_method={effective_spec} missing metrics: {missing}")
                if require_draft_tokens and metrics.get("vllm:spec_decode_num_draft_tokens_total", 0.0) <= 0.0:
                    problems.append("vllm:spec_decode_num_draft_tokens_total <= 0")
            checks.append(
                _check_result(
                    "metrics",
                    not problems,
                    "; ".join(problems) if problems else f"spec_method={effective_spec} spec_lines={len(spec_lines)}",
                    {
                        "spec_method": effective_spec,
                        "spec_line_count": len(spec_lines),
                        "metric_count": len(metrics),
                    },
                )
            )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        checks.append(_check_result("metrics", False, f"error: {exc}"))

    passed = all(c["ok"] for c in checks)
    return {
        "runner": "contract_check",
        "url": root,
        "model": chat_model,
        "spec_method": effective_spec,
        "passed": passed,
        "passed_count": sum(1 for c in checks if c["ok"]),
        "total_count": len(checks),
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="Server root URL (e.g. http://127.0.0.1:8080)")
    p.add_argument("--model", default=None, help="Served model ID (defaults to first from /v1/models)")
    p.add_argument("--spec-method", default=None, help="Expected spec mode ('off' or drafter name)")
    p.add_argument("--expect-tp-size", type=int, default=None, help="Assert /server_info tp_size matches")
    p.add_argument("--require-draft-tokens", action="store_true", help="When spec != off, require draft tokens > 0")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--json-out", default=None, help="Write JSON report to file")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_contract_check(
        base_url=args.url,
        model=args.model,
        spec_method=args.spec_method,
        expect_tp_size=args.expect_tp_size,
        require_draft_tokens=args.require_draft_tokens,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )
    text = json.dumps(report, indent=2)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
