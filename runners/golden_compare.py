#!/usr/bin/env python3
"""Compare golden-dump JSON or raw binary tensor/logit dumps (0-bit exact or tolerance).

Pure Python 3.9+ stdlib (no numpy needed).
Supports:
  - JSON golden dumps (automatically strips wall-clock fields such as `eval_ms` unless --strict-raw-cmp)
  - Raw binary dumps with --dtype {f32,f16,bf16,i32,u32,i64,u8}
  - --exact-0bit mode (byte-identical raw compare, or canonical stripped JSON compare)
  - Tolerance mode (--max-abs, --cos-min, plus nonfinite detection)

Exit codes: 0 pass, 1 mismatch/tolerance failure, 2 usage/IO error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DTYPE_INFO: Dict[str, Tuple[int, str]] = {
    "f32": (4, "f"),
    "f16": (2, "e"),
    "bf16": (2, "H"),
    "i32": (4, "i"),
    "u32": (4, "I"),
    "i64": (8, "q"),
    "u8": (1, "B"),
}


def _bf16_u16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u & 0xFFFF) << 16))[0]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_fields(obj: Any, drop: set) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_fields(v, drop) for k, v in obj.items() if k not in drop}
    if isinstance(obj, list):
        return [_strip_fields(v, drop) for v in obj]
    return obj


def _extract_numeric_vectors(a: Any, b: Any, prefix: str = "") -> Tuple[List[float], List[float], List[str]]:
    """Walk matching JSON structures collecting float leaves and structural mismatches."""
    va: List[float] = []
    vb: List[float] = []
    diffs: List[str] = []
    if type(a) is not type(b):
        # Allow int vs float comparison.
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
            va.append(float(a))
            vb.append(float(b))
            return va, vb, diffs
        diffs.append(f"{prefix or '<root>'}: type mismatch {type(a).__name__} vs {type(b).__name__}")
        return va, vb, diffs
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            diffs.append(f"{prefix or '<root>'}: keys mismatch")
            return va, vb, diffs
        for k in sorted(a.keys()):
            sub_p = f"{prefix}.{k}" if prefix else str(k)
            sa, sb, sd = _extract_numeric_vectors(a[k], b[k], sub_p)
            va.extend(sa)
            vb.extend(sb)
            diffs.extend(sd)
        return va, vb, diffs
    if isinstance(a, list):
        if len(a) != len(b):
            diffs.append(f"{prefix or '<root>'}: length mismatch {len(a)} vs {len(b)}")
            return va, vb, diffs
        for i, (xa, xb) in enumerate(zip(a, b)):
            sa, sb, sd = _extract_numeric_vectors(xa, xb, f"{prefix}[{i}]")
            va.extend(sa)
            vb.extend(sb)
            diffs.extend(sd)
        return va, vb, diffs
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        va.append(float(a))
        vb.append(float(b))
        return va, vb, diffs
    if a != b:
        diffs.append(f"{prefix or '<root>'}: {a!r} != {b!r}")
    return va, vb, diffs


def _compute_metrics(va: List[float], vb: List[float]) -> Dict[str, Any]:
    if len(va) != len(vb):
        raise ValueError(f"Vector length mismatch: {len(va)} vs {len(vb)}")
    nonfinite = 0
    max_abs = 0.0
    max_abs_idx: Optional[int] = None
    dot = 0.0
    na = 0.0
    nb = 0.0
    exact_diffs = 0
    for i, (x, y) in enumerate(zip(va, vb)):
        if not (math.isfinite(x) and math.isfinite(y)):
            nonfinite += 1
            exact_diffs += 1
            continue
        if x != y:
            exact_diffs += 1
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
            max_abs_idx = i
        dot += x * y
        na += x * x
        nb += y * y
    if nonfinite > 0:
        cos: Optional[float] = None
    elif na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = dot / math.sqrt(na * nb)
    return {
        "count": len(va),
        "nonfinite": nonfinite,
        "exact_diffs": exact_diffs,
        "max_abs": max_abs if nonfinite == 0 else None,
        "max_abs_index": max_abs_idx,
        "cos": cos,
    }


def _decode_binary(raw: bytes, dtype: str) -> List[float]:
    itemsize, fmt_char = DTYPE_INFO[dtype]
    if len(raw) % itemsize != 0:
        raise ValueError(f"Binary size {len(raw)} not a multiple of {dtype} itemsize {itemsize}")
    count = len(raw) // itemsize
    vals = struct.unpack(f"<{count}{fmt_char}", raw)
    if dtype == "bf16":
        return [_bf16_u16_to_f32(v) for v in vals]
    return [float(v) for v in vals]


def compare_files(
    path_a: Path,
    path_b: Path,
    fmt: str = "auto",
    dtype: str = "f32",
    exact_0bit: bool = False,
    strict_raw_cmp: bool = False,
    strip_fields: Optional[List[str]] = None,
    max_abs: Optional[float] = None,
    cos_min: Optional[float] = None,
) -> Dict[str, Any]:
    raw_a = path_a.read_bytes()
    raw_b = path_b.read_bytes()
    raw_identical = raw_a == raw_b

    resolved_fmt = fmt
    if resolved_fmt == "auto":
        if path_a.suffix.lower() == ".json" and path_b.suffix.lower() == ".json":
            resolved_fmt = "json"
        else:
            resolved_fmt = "binary"

    drop = set(strip_fields if strip_fields is not None else ["eval_ms"])
    report: Dict[str, Any] = {
        "runner": "golden_compare",
        "format": resolved_fmt,
        "dtype": dtype if resolved_fmt == "binary" else None,
        "baseline": str(path_a),
        "candidate": str(path_b),
        "raw_identical": raw_identical,
        "sha256_baseline": _sha256_bytes(raw_a),
        "sha256_candidate": _sha256_bytes(raw_b),
    }

    if resolved_fmt == "json":
        obj_a = json.loads(raw_a.decode("utf-8"))
        obj_b = json.loads(raw_b.decode("utf-8"))
        clean_a = _strip_fields(obj_a, drop) if not strict_raw_cmp else obj_a
        clean_b = _strip_fields(obj_b, drop) if not strict_raw_cmp else obj_b
        canon_a = json.dumps(clean_a, sort_keys=True, separators=(",", ":"))
        canon_b = json.dumps(clean_b, sort_keys=True, separators=(",", ":"))
        canon_identical = canon_a == canon_b
        report["stripped_fields"] = sorted(drop) if not strict_raw_cmp else []
        report["canonical_identical"] = canon_identical

        if exact_0bit:
            ok = raw_identical if strict_raw_cmp else canon_identical
            report["passed"] = ok
            report["mode"] = "exact-0bit-raw" if strict_raw_cmp else "exact-0bit-canonical"
            if not ok:
                report["reason"] = "raw bytes differ" if strict_raw_cmp else "canonical JSON differs"
            return report

        va, vb, struct_diffs = _extract_numeric_vectors(clean_a, clean_b)
        metrics = _compute_metrics(va, vb)
        report.update(metrics)
        report["structural_diffs"] = struct_diffs[:20]
        failures: List[str] = []
        if struct_diffs:
            failures.append(f"{len(struct_diffs)} structural/non-numeric diff(s)")
        if metrics["nonfinite"] > 0:
            failures.append(f"nonfinite={metrics['nonfinite']} > 0")
        if max_abs is not None and (metrics["max_abs"] is None or metrics["max_abs"] > max_abs):
            failures.append(f"max_abs={metrics['max_abs']} > {max_abs}")
        if cos_min is not None and (metrics["cos"] is None or metrics["cos"] < cos_min):
            failures.append(f"cos={metrics['cos']} < {cos_min}")
        if max_abs is None and cos_min is None and not canon_identical:
            failures.append("canonical JSON differs (no tolerance given)")
        report["mode"] = "tolerance"
        report["failures"] = failures
        report["passed"] = not failures
        return report

    # Binary mode
    if exact_0bit:
        report["mode"] = "exact-0bit-raw"
        report["passed"] = raw_identical
        if not raw_identical:
            min_len = min(len(raw_a), len(raw_b))
            first = next((i for i in range(min_len) if raw_a[i] != raw_b[i]), min_len)
            report["first_diff_byte"] = first
            report["size_baseline"] = len(raw_a)
            report["size_candidate"] = len(raw_b)
        return report

    if dtype not in DTYPE_INFO:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPE_INFO)}")
    va = _decode_binary(raw_a, dtype)
    vb = _decode_binary(raw_b, dtype)
    metrics = _compute_metrics(va, vb)
    report.update(metrics)
    failures = []
    if metrics["nonfinite"] > 0:
        failures.append(f"nonfinite={metrics['nonfinite']} > 0")
    if max_abs is not None and (metrics["max_abs"] is None or metrics["max_abs"] > max_abs):
        failures.append(f"max_abs={metrics['max_abs']} > {max_abs}")
    if cos_min is not None and (metrics["cos"] is None or metrics["cos"] < cos_min):
        failures.append(f"cos={metrics['cos']} < {cos_min}")
    if max_abs is None and cos_min is None and not raw_identical:
        failures.append("binary dumps differ (no tolerance given)")
    report["mode"] = "tolerance"
    report["failures"] = failures
    report["passed"] = not failures
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("baseline", help="Baseline dump file path")
    p.add_argument("candidate", help="Candidate dump file path")
    p.add_argument("--format", choices=("auto", "json", "binary"), default="auto")
    p.add_argument("--dtype", choices=sorted(DTYPE_INFO), default="f32")
    p.add_argument("--exact-0bit", action="store_true", help="Require exact 0-bit identity")
    p.add_argument("--strict-raw-cmp", action="store_true", help="Disable stripping of wall-clock JSON fields")
    p.add_argument("--strip-field", action="append", default=None, help="JSON field to strip (default: eval_ms)")
    p.add_argument("--max-abs", type=float, default=None, help="Maximum allowed absolute difference")
    p.add_argument("--cos-min", type=float, default=None, help="Minimum allowed cosine similarity")
    p.add_argument("--json-out", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = compare_files(
            Path(args.baseline),
            Path(args.candidate),
            fmt=args.format,
            dtype=args.dtype,
            exact_0bit=args.exact_0bit,
            strict_raw_cmp=args.strict_raw_cmp,
            strip_fields=args.strip_field,
            max_abs=args.max_abs,
            cos_min=args.cos_min,
        )
    except (OSError, json.JSONDecodeError, ValueError, struct.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
