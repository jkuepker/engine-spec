#!/usr/bin/env python3
"""Validate engine-parity.yaml schema/parity and optionally check live local git repos for drift.

Pure Python 3.9+ stdlib (includes a strict YAML subset parser; uses PyYAML only if installed
as an optional cross-check).

Checks:
  - schema_version (int == 1), updated_at
  - shared_runtimes[] required fields (id, repo_path, remote_url, head_sha)
  - engines[] required fields + armature.{status,submodule_path,pinned_sha,engine_commit,last_verified,adopted_modules}
  - models[] required fields + cells key parity across all declared engines
  - api_surface[] required fields + cells key parity across all declared engines
  - With --live-repos: inspects local repo git HEADs and `third_party/armature` submodule pins,
    flagging `armature_behind` and `stale_matrix` drift.

Exit codes: 0 valid (and no drift if --fail-on-drift), 1 schema invalid (or drift with --fail-on-drift), 2 IO error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MATRIX_PATH = Path(__file__).resolve().parent.parent / "engine-parity.yaml"
VALID_MODEL_STATUS = {"supported", "in_progress", "planned", "blocked", "not_applicable"}
VALID_API_STATUS = {"pass", "fail", "partial", "planned", "not_applicable"}
VALID_ARMATURE_STATUS = {"adopted", "in_progress", "planned", "not_applicable"}


class YamlParseError(ValueError):
    pass


# --------------------------------------------------------------------------- minimal strict YAML subset parser
def _strip_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and in_dq:
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _split_inline_list(inner: str) -> List[str]:
    items: List[str] = []
    cur: List[str] = []
    in_sq = False
    in_dq = False
    depth = 0
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and in_dq:
            cur.append(ch)
            if i + 1 < len(inner):
                cur.append(inner[i + 1])
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            cur.append(ch)
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
            cur.append(ch)
        elif not in_sq and not in_dq:
            if ch in "[{":
                depth += 1
                cur.append(ch)
            elif ch in "]}":
                depth -= 1
                cur.append(ch)
            elif ch == "," and depth == 0:
                items.append("".join(cur).strip())
                cur = []
                i += 1
                continue
            else:
                cur.append(ch)
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _has_unquoted_colon(text: str) -> bool:
    in_sq = False
    in_dq = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and in_dq:
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == ":" and not in_sq and not in_dq:
            if i + 1 == len(text) or text[i + 1].isspace():
                return True
        i += 1
    return False


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        try:
            return json.loads(s)
        except json.JSONDecodeError as exc:
            raise YamlParseError(f"invalid double-quoted scalar {s!r}: {exc}") from exc
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(tok) for tok in _split_inline_list(inner)]
    if s == "{}":
        return {}
    try:
        if s.startswith("0x") or s.startswith("0X"):
            return int(s, 16)
        if any(c in s for c in (".", "e", "E")) and not any(c.isalpha() and c not in "eE" for c in s):
            return float(s)
        return int(s)
    except ValueError:
        return s


def _split_kv(text: str, lineno: int) -> Tuple[str, str]:
    in_sq = False
    in_dq = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and in_dq:
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == ":" and not in_sq and not in_dq:
            if i + 1 == len(text) or text[i + 1].isspace():
                key = text[:i].strip()
                if (key.startswith('"') and key.endswith('"')) or (key.startswith("'") and key.endswith("'")):
                    key = str(_parse_scalar(key))
                if not key:
                    raise YamlParseError(f"Line {lineno}: empty mapping key")
                return key, text[i + 1 :].strip()
        i += 1
    raise YamlParseError(f"Line {lineno}: expected 'key: value' mapping entry, got {text!r}")


def parse_yaml_stdlib(text: str) -> Any:
    """Parse a clean YAML subset (mappings, sequences, inline lists, scalars) with duplicate-key rejection."""
    tokens: List[Tuple[int, int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
            raise YamlParseError(f"Line {lineno}: tabs are not allowed in indentation")
        stripped = _strip_comment(raw)
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        tokens.append((lineno, indent, stripped.lstrip(" ")))

    if not tokens:
        return None

    idx = 0

    def parse_node(expected_indent: int) -> Any:
        nonlocal idx
        lineno, indent, content = tokens[idx]
        if indent != expected_indent:
            raise YamlParseError(f"Line {lineno}: unexpected indentation {indent} (expected {expected_indent})")
        if content == "-" or content.startswith("- "):
            return parse_list(expected_indent)
        return parse_map(expected_indent)

    def parse_list(base_indent: int) -> List[Any]:
        nonlocal idx
        out: List[Any] = []
        while idx < len(tokens):
            lineno, indent, content = tokens[idx]
            if indent < base_indent:
                break
            if indent > base_indent:
                raise YamlParseError(f"Line {lineno}: unexpected indent inside list")
            if not (content == "-" or content.startswith("- ")):
                break
            rest = content[1:].strip()
            idx += 1
            if not rest:
                if idx < len(tokens) and tokens[idx][1] > base_indent:
                    out.append(parse_node(tokens[idx][1]))
                else:
                    out.append(None)
            elif _has_unquoted_colon(rest):
                key, val = _split_kv(rest, lineno)
                item: Dict[str, Any] = {}
                if val == "":
                    if idx < len(tokens) and tokens[idx][1] > base_indent + 2:
                        item[key] = parse_node(tokens[idx][1])
                    else:
                        item[key] = None
                else:
                    item[key] = _parse_scalar(val)
                if idx < len(tokens) and tokens[idx][1] > base_indent:
                    extra_indent = tokens[idx][1]
                    extra = parse_map(extra_indent)
                    for ek, ev in extra.items():
                        if ek in item:
                            raise YamlParseError(f"Line {lineno}: duplicate key {ek!r} in list item")
                        item[ek] = ev
                out.append(item)
            else:
                out.append(_parse_scalar(rest))
        return out

    def parse_map(base_indent: int) -> Dict[str, Any]:
        nonlocal idx
        out: Dict[str, Any] = {}
        while idx < len(tokens):
            lineno, indent, content = tokens[idx]
            if indent < base_indent:
                break
            if indent > base_indent:
                raise YamlParseError(f"Line {lineno}: unexpected indent inside mapping")
            if content == "-" or content.startswith("- "):
                break
            key, val = _split_kv(content, lineno)
            if key in out:
                raise YamlParseError(f"Line {lineno}: duplicate mapping key {key!r}")
            idx += 1
            if val == "":
                if idx < len(tokens) and tokens[idx][1] > base_indent:
                    out[key] = parse_node(tokens[idx][1])
                else:
                    out[key] = None
            else:
                out[key] = _parse_scalar(val)
        return out

    result = parse_node(tokens[0][1])
    if idx != len(tokens):
        lineno, _, content = tokens[idx]
        raise YamlParseError(f"Line {lineno}: trailing unexpected content {content!r}")
    return result


def load_yaml_file(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    data = parse_yaml_stdlib(raw)
    # Cross-check with PyYAML if available in the runtime environment.
    try:
        import yaml  # type: ignore
    except ImportError:
        return data
    py_data = yaml.safe_load(raw)
    if data != py_data:
        raise YamlParseError("Stdlib YAML parse differs from yaml.safe_load")
    return data


# --------------------------------------------------------------------------- schema validation
def validate_matrix_schema(doc: Any) -> Tuple[List[str], Dict[str, Any]]:
    errors: List[str] = []
    if not isinstance(doc, dict):
        return ["Top-level document must be a mapping"], {}

    sv = doc.get("schema_version")
    if isinstance(sv, bool) or sv != 1:
        errors.append(f"schema_version must be 1, got {sv!r}")
    if not isinstance(doc.get("updated_at"), str) or not doc["updated_at"]:
        errors.append("updated_at must be a non-empty string")

    runtimes = doc.get("shared_runtimes")
    if not isinstance(runtimes, list) or not runtimes:
        errors.append("shared_runtimes must be a non-empty list")
        runtimes = []
    for i, rt in enumerate(runtimes):
        if not isinstance(rt, dict):
            errors.append(f"shared_runtimes[{i}] must be a mapping")
            continue
        for req in ("id", "repo_path", "remote_url", "head_sha"):
            if not isinstance(rt.get(req), str) or not rt[req]:
                errors.append(f"shared_runtimes[{i}].{req} must be a non-empty string")

    engines = doc.get("engines")
    if not isinstance(engines, list) or not engines:
        errors.append("engines must be a non-empty list")
        engines = []
    engine_ids: List[str] = []
    for i, eng in enumerate(engines):
        if not isinstance(eng, dict):
            errors.append(f"engines[{i}] must be a mapping")
            continue
        eid = eng.get("id")
        if not isinstance(eid, str) or not eid:
            errors.append(f"engines[{i}].id must be a non-empty string")
            continue
        if eid in engine_ids:
            errors.append(f"duplicate engine id {eid!r}")
        engine_ids.append(eid)
        for req in ("name", "platform", "host", "repo_path", "remote_url"):
            if not isinstance(eng.get(req), str) or not eng[req]:
                errors.append(f"engines[{eid}].{req} must be a non-empty string")
        arm = eng.get("armature")
        if not isinstance(arm, dict):
            errors.append(f"engines[{eid}].armature must be a mapping")
            continue
        if arm.get("status") not in VALID_ARMATURE_STATUS:
            errors.append(f"engines[{eid}].armature.status invalid: {arm.get('status')!r}")
        for req in ("submodule_path", "pinned_sha", "engine_commit", "last_verified"):
            if not isinstance(arm.get(req), str) or not arm[req]:
                errors.append(f"engines[{eid}].armature.{req} must be a non-empty string")
        if not isinstance(arm.get("adopted_modules"), list):
            errors.append(f"engines[{eid}].armature.adopted_modules must be a list")

    engine_set = set(engine_ids)

    models = doc.get("models")
    if not isinstance(models, list) or not models:
        errors.append("models must be a non-empty list")
        models = []
    seen_models: set = set()
    for i, mod in enumerate(models):
        if not isinstance(mod, dict):
            errors.append(f"models[{i}] must be a mapping")
            continue
        mid = mod.get("id")
        if not isinstance(mid, str) or not mid:
            errors.append(f"models[{i}].id must be a non-empty string")
            continue
        if mid in seen_models:
            errors.append(f"duplicate model id {mid!r}")
        seen_models.add(mid)
        if not isinstance(mod.get("display_name"), str) or not mod["display_name"]:
            errors.append(f"models[{mid}].display_name must be a non-empty string")
        cells = mod.get("cells")
        if not isinstance(cells, dict):
            errors.append(f"models[{mid}].cells must be a mapping")
            continue
        if set(cells.keys()) != engine_set:
            errors.append(f"models[{mid}].cells keys {sorted(cells.keys())} != engines {sorted(engine_set)}")
        for eid, cell in cells.items():
            if not isinstance(cell, dict):
                errors.append(f"models[{mid}].cells.{eid} must be a mapping")
                continue
            if cell.get("status") not in VALID_MODEL_STATUS:
                errors.append(f"models[{mid}].cells.{eid}.status invalid: {cell.get('status')!r}")
            for list_field in ("quants", "drafters", "blockers"):
                if not isinstance(cell.get(list_field), list):
                    errors.append(f"models[{mid}].cells.{eid}.{list_field} must be a list")
            for num_field in ("betterbench_tok_s", "gsm8k"):
                val = cell.get(num_field)
                if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                    errors.append(f"models[{mid}].cells.{eid}.{num_field} must be numeric or null")

    api_surface = doc.get("api_surface")
    if not isinstance(api_surface, list) or not api_surface:
        errors.append("api_surface must be a non-empty list")
        api_surface = []
    for i, entry in enumerate(api_surface):
        if not isinstance(entry, dict):
            errors.append(f"api_surface[{i}] must be a mapping")
            continue
        cname = entry.get("contract")
        if not isinstance(cname, str) or not cname:
            errors.append(f"api_surface[{i}].contract must be a non-empty string")
            continue
        if not isinstance(entry.get("kind"), str) or not entry["kind"]:
            errors.append(f"api_surface[{cname}].kind must be a non-empty string")
        cells = entry.get("cells")
        if not isinstance(cells, dict):
            errors.append(f"api_surface[{cname}].cells must be a mapping")
            continue
        if set(cells.keys()) != engine_set:
            errors.append(f"api_surface[{cname}].cells keys {sorted(cells.keys())} != engines {sorted(engine_set)}")
        for eid, st in cells.items():
            if st not in VALID_API_STATUS:
                errors.append(f"api_surface[{cname}].cells.{eid} invalid status: {st!r}")

    stats = {
        "schema_version": doc.get("schema_version"),
        "shared_runtimes": len(runtimes),
        "engines": len(engines),
        "models": len(models),
        "api_surface": len(api_surface),
        "shared_lessons": len(doc.get("shared_lessons") or []),
    }
    return errors, stats


# --------------------------------------------------------------------------- live repo drift checks
def _git_head(repo_path: Path) -> Optional[str]:
    if not (repo_path / ".git").exists():
        return None
    res = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "--short=7", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        return None
    return res.stdout.strip()


def _git_submodule_pin(parent_repo: Path, sub_rel: str) -> Optional[str]:
    pin = _git_head(parent_repo / sub_rel)
    if pin is not None:
        return pin
    res = subprocess.run(
        ["git", "-C", str(parent_repo), "ls-tree", "HEAD", "--", sub_rel],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        # Format: 160000 commit <full_sha>\t<path>
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "160000" and parts[1] == "commit":
            return parts[2][:7]
    return None


def _sha_matches(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    return a.startswith(b) or b.startswith(a)


def check_live_repos(doc: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    drift: List[Dict[str, Any]] = []
    observed: Dict[str, Any] = {"shared_runtimes": {}, "engines": {}}

    armature_live_head: Optional[str] = None
    for rt in doc.get("shared_runtimes") or []:
        rid = rt["id"]
        live = _git_head(Path(rt["repo_path"]))
        observed["shared_runtimes"][rid] = {"matrix_sha": rt["head_sha"], "live_sha": live}
        if rid == "armature":
            armature_live_head = live
        if live is None:
            drift.append({"kind": "missing_repo", "target": rid, "path": rt["repo_path"]})
        elif not _sha_matches(live, rt["head_sha"]):
            drift.append(
                {
                    "kind": "stale_matrix",
                    "target": f"shared_runtimes.{rid}.head_sha",
                    "matrix_sha": rt["head_sha"],
                    "live_sha": live,
                }
            )

    engine_live_heads: Dict[str, Optional[str]] = {}
    for eng in doc.get("engines") or []:
        eid = eng["id"]
        rpath = Path(eng["repo_path"])
        live_head = _git_head(rpath)
        engine_live_heads[eid] = live_head
        arm = eng.get("armature") or {}
        sub_rel = arm.get("submodule_path", "third_party/armature")
        live_pin = _git_submodule_pin(rpath, sub_rel) if live_head is not None else None
        observed["engines"][eid] = {
            "matrix_engine_commit": arm.get("engine_commit"),
            "live_head": live_head,
            "matrix_pinned_sha": arm.get("pinned_sha"),
            "live_pinned_sha": live_pin,
        }
        if live_head is None:
            drift.append({"kind": "missing_repo", "target": eid, "path": str(rpath)})
            continue
        if not _sha_matches(live_head, arm.get("engine_commit")):
            drift.append(
                {
                    "kind": "stale_matrix",
                    "target": f"engines.{eid}.armature.engine_commit",
                    "matrix_sha": arm.get("engine_commit"),
                    "live_sha": live_head,
                }
            )
        if live_pin and arm.get("pinned_sha") and not _sha_matches(live_pin, arm.get("pinned_sha")):
            drift.append(
                {
                    "kind": "stale_matrix",
                    "target": f"engines.{eid}.armature.pinned_sha",
                    "matrix_sha": arm.get("pinned_sha"),
                    "live_sha": live_pin,
                }
            )
        if armature_live_head and live_pin and not _sha_matches(live_pin, armature_live_head):
            drift.append(
                {
                    "kind": "armature_behind",
                    "target": f"engines.{eid}",
                    "pinned_sha": live_pin,
                    "armature_head": armature_live_head,
                }
            )

    for mod in doc.get("models") or []:
        mid = mod["id"]
        for eid, cell in (mod.get("cells") or {}).items():
            lvc = cell.get("last_verified_commit")
            live_head = engine_live_heads.get(eid)
            if lvc and live_head and not _sha_matches(live_head, lvc):
                drift.append(
                    {
                        "kind": "stale_matrix",
                        "target": f"models.{mid}.cells.{eid}.last_verified_commit",
                        "matrix_sha": lvc,
                        "live_sha": live_head,
                    }
                )

    return drift, observed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", default=str(DEFAULT_MATRIX_PATH), help="Path to engine-parity.yaml")
    p.add_argument("--live-repos", action="store_true", help="Cross-check local git HEADs & submodule pins")
    p.add_argument("--fail-on-drift", action="store_true", help="Exit 1 when --live-repos detects drift")
    p.add_argument("--json-out", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    mpath = Path(args.matrix)
    try:
        doc = load_yaml_file(mpath)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except YamlParseError as exc:
        report = {"runner": "validate_matrix", "matrix": str(mpath), "passed": False, "errors": [f"YAML parse error: {exc}"]}
        print(json.dumps(report, indent=2))
        return 1

    errors, stats = validate_matrix_schema(doc)
    drift: List[Dict[str, Any]] = []
    observed: Optional[Dict[str, Any]] = None
    if not errors and args.live_repos:
        drift, observed = check_live_repos(doc)

    passed = not errors and not (args.fail_on_drift and drift)
    report = {
        "runner": "validate_matrix",
        "matrix": str(mpath),
        "passed": passed,
        "stats": stats,
        "errors": errors,
        "drift_count": len(drift),
        "drift": drift,
    }
    if observed is not None:
        report["observed"] = observed

    text = json.dumps(report, indent=2)
    if args.json_out:
        op = Path(args.json_out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
