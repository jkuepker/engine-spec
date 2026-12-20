#!/usr/bin/env python3
"""Unit tests for all 5 engine-spec runners using a local mock http.server (no GPU / external network)."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "runners"))

import contract_check  # noqa: E402
import golden_compare  # noqa: E402
import kl21_gate  # noqa: E402
import t0_parity  # noqa: E402
import validate_matrix  # noqa: E402


class MockState:
    def __init__(self) -> None:
        self.spec_method = "off"
        self.tp_size = 2
        self.leak_spec_metric = False
        self.omit_spec_metric_when_on = False
        self.drop_sse_done = False
        self.emit_reasoning_on_disabled = False
        self.chat_reply_prefix = "RESP:"
        self.token_id_offset = 0
        self.return_nan_logprob = False
        self.logprob_shift = 0.0
        self.force_empty_chat = False


def make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_text(self, code: int, text: str, ctype: str = "text/plain; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_text(200, "ok")
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": "mock-model", "max_model_len": 32768}]},
                )
            elif self.path == "/server_info":
                self._send_json(
                    200,
                    {"tp_size": state.tp_size, "spec_method": state.spec_method, "max_model_len": 32768},
                )
            elif self.path == "/slots":
                self._send_json(200, [{"id": 0, "state": "idle", "n_ctx": 32768}])
            elif self.path == "/metrics":
                lines = [
                    "# HELP vllm:num_requests_running Running requests",
                    "# TYPE vllm:num_requests_running gauge",
                    "vllm:num_requests_running 0",
                ]
                emit_spec = (state.spec_method != "off" and not state.omit_spec_metric_when_on) or state.leak_spec_metric
                if emit_spec:
                    lines.extend(
                        [
                            "# HELP vllm:spec_decode_num_drafts_total Draft count",
                            "# TYPE vllm:spec_decode_num_drafts_total counter",
                            "vllm:spec_decode_num_drafts_total 5",
                            "vllm:spec_decode_num_draft_tokens_total 20",
                            "vllm:spec_decode_num_accepted_tokens_total 12",
                        ]
                    )
                self._send_text(200, "\n".join(lines) + "\n", "text/plain; version=0.0.4; charset=utf-8")
            else:
                self._send_text(404, "not found")

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/chat/completions":
                prompt = (body.get("messages") or [{}])[0].get("content", "")
                if body.get("stream"):
                    chunks = [
                        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hello "}}]}',
                        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}]}',
                    ]
                    if not state.drop_sse_done:
                        chunks.append("data: [DONE]")
                    self._send_text(200, "\n\n".join(chunks) + "\n\n", "text/event-stream")
                    return
                if state.force_empty_chat:
                    self._send_json(
                        200,
                        {
                            "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                            "usage": {"completion_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 0}},
                        },
                    )
                    return
                rtok = 0
                msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": f"{state.chat_reply_prefix}{prompt[:24]}",
                }
                kwargs = body.get("chat_template_kwargs") or {}
                if kwargs.get("enable_thinking") is False and state.emit_reasoning_on_disabled:
                    msg["reasoning_content"] = "hmm let me think"
                    rtok = 4
                toks = [100 + state.token_id_offset, 101, 102]
                self._send_json(
                    200,
                    {
                        "id": "mock-1",
                        "choices": [
                            {
                                "index": 0,
                                "message": msg,
                                "token_ids": toks,
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 8,
                            "completion_tokens": len(toks),
                            "total_tokens": 8 + len(toks),
                            "completion_tokens_details": {"reasoning_tokens": rtok},
                        },
                    },
                )
            elif self.path == "/v1/completions":
                shift = state.logprob_shift
                row1 = {"10": math.log(0.8) - shift, "11": math.log(0.15) + shift / 2.0, "12": math.log(0.05)}
                row2 = {"20": math.log(0.7), "21": math.log(0.2), "22": math.log(0.05)}
                if state.return_nan_logprob:
                    # Inject NaN as raw JSON text so the runner catches it end-to-end.
                    raw = (
                        '{"choices":[{"text":"ok","prompt_logprobs":[null,{"10":NaN,"11":-1.8},{"20":-0.36,"21":-1.61}]}]}'
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json(200, {"choices": [{"text": "ok", "prompt_logprobs": [None, row1, row2]}]})
            else:
                self._send_text(404, "not found")

    return Handler


class MockServer:
    def __init__(self, state: MockState) -> None:
        self.state = state
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "MockServer":
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class TestContractCheck(unittest.TestCase):
    def test_pass_spec_off_and_on(self) -> None:
        st = MockState()
        with MockServer(st) as srv:
            rep_off = contract_check.run_contract_check(srv.url, expect_tp_size=2)
            self.assertTrue(rep_off["passed"], rep_off)
            self.assertEqual(rep_off["passed_count"], rep_off["total_count"])

            st.spec_method = "dflash2"
            rep_on = contract_check.run_contract_check(srv.url, expect_tp_size=2, require_draft_tokens=True)
            self.assertTrue(rep_on["passed"], rep_on)

    def test_fail_leaked_spec_metric_when_off(self) -> None:
        st = MockState()
        st.leak_spec_metric = True
        with MockServer(st) as srv:
            rep = contract_check.run_contract_check(srv.url, spec_method="off")
            self.assertFalse(rep["passed"])
            metrics_chk = next(c for c in rep["checks"] if c["check"] == "metrics")
            self.assertFalse(metrics_chk["ok"])
            self.assertIn("leaked", metrics_chk["detail"])

    def test_fail_missing_sse_done_and_reasoning_and_tp_mismatch(self) -> None:
        st = MockState()
        st.drop_sse_done = True
        st.emit_reasoning_on_disabled = True
        st.tp_size = 1
        with MockServer(st) as srv:
            rep = contract_check.run_contract_check(srv.url, expect_tp_size=2)
            self.assertFalse(rep["passed"])
            by_name = {c["check"]: c for c in rep["checks"]}
            self.assertFalse(by_name["server_info"]["ok"])
            self.assertFalse(by_name["chat_stream_sse"]["ok"])
            self.assertFalse(by_name["enable_thinking_false"]["ok"])

    def test_fail_missing_spec_metrics_when_enabled(self) -> None:
        st = MockState()
        st.spec_method = "mtp"
        st.omit_spec_metric_when_on = True
        with MockServer(st) as srv:
            rc = contract_check.main(["--url", srv.url, "--spec-method", "mtp"])
            self.assertEqual(rc, 1)


class TestT0Parity(unittest.TestCase):
    def test_live_match_and_snapshot_roundtrip(self) -> None:
        st1, st2 = MockState(), MockState()
        with MockServer(st1) as s1, MockServer(st2) as s2, tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "base.json"
            self.assertEqual(
                t0_parity.main(["--url", s1.url, "--spec", "off", "--dump-baseline", str(snap)]),
                0,
            )
            self.assertEqual(
                t0_parity.main(["--baseline-file", str(snap), "--candidate-url", s2.url, "--spec", "dflash2"]),
                0,
            )

    def test_divergence_reports_exact_char_and_token(self) -> None:
        st1, st2 = MockState(), MockState()
        st2.chat_reply_prefix = "DIFF:"
        st2.token_id_offset = 7
        with MockServer(st1) as s1, MockServer(st2) as s2, tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            rc = t0_parity.main(
                ["--baseline-url", s1.url, "--candidate-url", s2.url, "--json-out", str(out)]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(rep["passed"])
            self.assertEqual(rep["matched"], 0)
            r0 = rep["results"][0]
            self.assertEqual(r0["first_diff_char"], 0)
            self.assertEqual(r0["first_diff_token"], 0)
            self.assertEqual(r0["baseline_token"], 100)
            self.assertEqual(r0["candidate_token"], 107)

    def test_empty_output_fails(self) -> None:
        st = MockState()
        st.force_empty_chat = True
        with MockServer(st) as srv:
            self.assertEqual(t0_parity.main(["--baseline-url", srv.url, "--candidate-url", srv.url]), 1)


class TestKl21Gate(unittest.TestCase):
    def test_identical_passes_zero_kl(self) -> None:
        st = MockState()
        with MockServer(st) as srv, tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref.json"
            out = Path(td) / "kl.json"
            self.assertEqual(
                kl21_gate.main(["--url", srv.url, "--model", "mock", "--prompt", "hi", "--dump-baseline", str(ref)]),
                0,
            )
            rc = kl21_gate.main(
                ["--baseline-file", str(ref), "--candidate-url", srv.url, "--model", "mock", "--prompt", "hi", "--json-out", str(out)]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["nonfinite_count"], 0)
            self.assertAlmostEqual(rep["mean_kl21"], 0.0, places=9)

    def test_nan_fails_gate(self) -> None:
        st_ref, st_bad = MockState(), MockState()
        st_bad.return_nan_logprob = True
        with MockServer(st_ref) as s_ref, MockServer(st_bad) as s_bad, tempfile.TemporaryDirectory() as td:
            out = Path(td) / "kl_nan.json"
            rc = kl21_gate.main(
                ["--baseline-url", s_ref.url, "--candidate-url", s_bad.url, "--prompt", "hi", "--json-out", str(out)]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(rep["passed"])
            self.assertGreater(rep["nonfinite_count"], 0)

    def test_threshold_failure_offline(self) -> None:
        ref = {"records": [{"id": "p0", "rows": [{"1": math.log(0.9), "2": math.log(0.08)}]}]}
        cand = {"records": [{"id": "p0", "rows": [{"1": math.log(0.1), "2": math.log(0.85)}]}]}
        with tempfile.TemporaryDirectory() as td:
            rf, cf = Path(td) / "r.json", Path(td) / "c.json"
            rf.write_text(json.dumps(ref), encoding="utf-8")
            cf.write_text(json.dumps(cand), encoding="utf-8")
            rc = kl21_gate.main(["--baseline-file", str(rf), "--candidate-file", str(cf), "--max-kl", "0.05"])
            self.assertEqual(rc, 1)

    def test_inf_null_overflow_and_toplevel_prompt_logprobs(self) -> None:
        # Overflow (> 709.78), Inf, and {"logprob": null} must all fail cleanly as nonfinite.
        ref = {"records": [{"id": "p0", "rows": [{"1": math.log(0.8), "2": math.log(0.15)}]}]}
        for bad_row in (
            {"1": math.inf, "2": -2.0},
            {"1": {"logprob": None}, "2": -2.0},
            {"1": 1000.0, "2": -2.0},
        ):
            cand = {"records": [{"id": "p0", "rows": [bad_row]}]}
            rep = kl21_gate.evaluate_kl21(ref, cand)
            self.assertFalse(rep["passed"], bad_row)
            self.assertEqual(rep["nonfinite_count"], 1, bad_row)
        # Top-level prompt_logprobs fallback (vLLM-style response body).
        extracted = kl21_gate._extract_prompt_logprobs(
            {"choices": [{"text": "ok"}], "prompt_logprobs": [None, {"5": {"logprob": -0.2}}]}
        )
        self.assertEqual(extracted, [None, {5: -0.2}])


class TestGoldenCompare(unittest.TestCase):
    def test_json_strip_eval_ms_vs_strict_raw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a.json", Path(td) / "b.json"
            a.write_text(json.dumps({"prompts": [{"id": "p0", "eval_ms": 1.2, "logits": [1.0, 2.0]}]}))
            b.write_text(json.dumps({"prompts": [{"id": "p0", "eval_ms": 9.8, "logits": [1.0, 2.0]}]}))
            self.assertEqual(golden_compare.main([str(a), str(b), "--exact-0bit"]), 0)
            self.assertEqual(golden_compare.main([str(a), str(b), "--exact-0bit", "--strict-raw-cmp"]), 1)

    def test_binary_f32_and_bf16_exact_and_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fa, fb = Path(td) / "a.bin", Path(td) / "b.bin"
            fa.write_bytes(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
            fb.write_bytes(struct.pack("<4f", 1.0, 2.001, 3.0, 4.0))
            self.assertEqual(golden_compare.main([str(fa), str(fb), "--format", "binary", "--exact-0bit"]), 1)
            self.assertEqual(
                golden_compare.main([str(fa), str(fb), "--format", "binary", "--dtype", "f32", "--max-abs", "0.01", "--cos-min", "0.9999"]),
                0,
            )
            self.assertEqual(
                golden_compare.main([str(fa), str(fb), "--format", "binary", "--dtype", "f32", "--max-abs", "1e-5"]),
                1,
            )
            # BF16 test: 1.0 = 0x3F80, 2.0 = 0x4000
            ba, bb = Path(td) / "a.bf16", Path(td) / "b.bf16"
            ba.write_bytes(struct.pack("<2H", 0x3F80, 0x4000))
            bb.write_bytes(struct.pack("<2H", 0x3F80, 0x4000))
            self.assertEqual(golden_compare.main([str(ba), str(bb), "--format", "binary", "--dtype", "bf16", "--exact-0bit"]), 0)
            # NaN fails tolerance mode
            nf = Path(td) / "nan.bin"
            nf.write_bytes(struct.pack("<4f", 1.0, float("nan"), 3.0, 4.0))
            self.assertEqual(
                golden_compare.main([str(fa), str(nf), "--format", "binary", "--dtype", "f32", "--max-abs", "10.0"]),
                1,
            )


class TestValidateMatrix(unittest.TestCase):
    def test_real_engine_parity_yaml_valid(self) -> None:
        matrix = REPO_ROOT / "engine-parity.yaml"
        doc = validate_matrix.load_yaml_file(matrix)
        errors, stats = validate_matrix.validate_matrix_schema(doc)
        self.assertEqual(errors, [])
        self.assertEqual(stats["engines"], 3)
        self.assertEqual(stats["models"], 5)
        self.assertEqual(stats["api_surface"], 8)

    def test_malformed_and_mismatched_cells_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_yaml = Path(td) / "bad.yaml"
            bad_yaml.write_text("schema_version: 1\nschema_version: 2\n", encoding="utf-8")
            self.assertEqual(validate_matrix.main(["--matrix", str(bad_yaml)]), 1)

            mismatch = Path(td) / "mismatch.yaml"
            mismatch.write_text(
                """
schema_version: 1
updated_at: "2026-12-20"
shared_runtimes:
  - id: armature
    repo_path: "/nonexistent/armature"
    remote_url: "https://example.invalid/armature.git"
    head_sha: "abc1234"
engines:
  - id: alpha
    name: alpha
    platform: "cpu"
    host: "local"
    repo_path: "/nonexistent/alpha"
    remote_url: "https://example.invalid/alpha.git"
    armature:
      status: adopted
      submodule_path: "third_party/armature"
      pinned_sha: "abc1234"
      engine_commit: "def5678"
      last_verified: "2026-12-20"
      adopted_modules: ["headers"]
  - id: beta
    name: beta
    platform: "cpu"
    host: "local"
    repo_path: "/nonexistent/beta"
    remote_url: "https://example.invalid/beta.git"
    armature:
      status: adopted
      submodule_path: "third_party/armature"
      pinned_sha: "abc1234"
      engine_commit: "def5678"
      last_verified: "2026-12-20"
      adopted_modules: ["headers"]
models:
  - id: m1
    display_name: "M1"
    cells:
      alpha:
        status: supported
        quants: []
        drafters: []
        betterbench_tok_s: null
        gsm8k: null
        blockers: []
api_surface:
  - contract: "/v1/models"
    kind: http
    cells:
      alpha: pass
      beta: pass
""".lstrip(),
                encoding="utf-8",
            )
            self.assertEqual(validate_matrix.main(["--matrix", str(mismatch)]), 1)

    def test_live_repo_drift_detection(self) -> None:
        git = shutil.which("git")
        if not git:
            self.skipTest("git not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arm = root / "armature"
            eng = root / "alpha"
            sub = eng / "third_party" / "armature"
            for repo in (arm, eng, sub):
                repo.mkdir(parents=True)
                subprocess.run([git, "init", "-q"], cwd=repo, check=True)
                subprocess.run([git, "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
                subprocess.run([git, "config", "user.name", "t"], cwd=repo, check=True)
                (repo / "f.txt").write_text(repo.name, encoding="utf-8")
                subprocess.run([git, "add", "f.txt"], cwd=repo, check=True)
                subprocess.run([git, "commit", "-qm", "init"], cwd=repo, check=True)
            # Advance armature ahead of submodule pin.
            (arm / "f.txt").write_text("v2", encoding="utf-8")
            subprocess.run([git, "add", "f.txt"], cwd=arm, check=True)
            subprocess.run([git, "commit", "-qm", "v2"], cwd=arm, check=True)
            sub_sha = subprocess.check_output([git, "rev-parse", "--short=7", "HEAD"], cwd=sub, text=True).strip()
            eng_sha = subprocess.check_output([git, "rev-parse", "--short=7", "HEAD"], cwd=eng, text=True).strip()
            doc = {
                "shared_runtimes": [{"id": "armature", "repo_path": str(arm), "remote_url": "x", "head_sha": sub_sha}],
                "engines": [
                    {
                        "id": "alpha",
                        "repo_path": str(eng),
                        "armature": {
                            "submodule_path": "third_party/armature",
                            "pinned_sha": sub_sha,
                            "engine_commit": eng_sha,
                        },
                    }
                ],
                "models": [],
            }
            drift, _ = validate_matrix.check_live_repos(doc)
            kinds = {d["kind"] for d in drift}
            self.assertIn("stale_matrix", kinds)
            self.assertIn("armature_behind", kinds)

    def test_quoted_colon_list_malformed_scalar_and_empty_submodule_dir(self) -> None:
        doc = validate_matrix.parse_yaml_stdlib('items:\n  - "Disk space constraint: 18 GiB free"\n')
        self.assertEqual(doc, {"items": ["Disk space constraint: 18 GiB free"]})
        # Malformed double-quoted scalar -> YamlParseError / exit 1 (not JSONDecodeError).
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_quote.yaml"
            bad.write_text('name: "unterminated \\q escape"\n', encoding="utf-8")
            self.assertEqual(validate_matrix.main(["--matrix", str(bad)]), 1)
            # Bool schema_version rejected.
            errors, _ = validate_matrix.validate_matrix_schema({"schema_version": True, "updated_at": "2026-12-20"})
            self.assertTrue(any("schema_version" in e for e in errors))
            # Uninitialized empty submodule dir must NOT inherit parent repo HEAD.
            git = shutil.which("git")
            if git:
                parent = Path(td) / "parent"
                empty_sub = parent / "third_party" / "armature"
                empty_sub.mkdir(parents=True)
                subprocess.run([git, "init", "-q"], cwd=parent, check=True)
                subprocess.run([git, "config", "user.email", "t@example.invalid"], cwd=parent, check=True)
                subprocess.run([git, "config", "user.name", "t"], cwd=parent, check=True)
                (parent / "a.txt").write_text("hi", encoding="utf-8")
                subprocess.run([git, "add", "a.txt"], cwd=parent, check=True)
                subprocess.run([git, "commit", "-qm", "init"], cwd=parent, check=True)
                self.assertIsNone(validate_matrix._git_head(empty_sub))
                self.assertIsNone(validate_matrix._git_submodule_pin(parent, "third_party/armature"))

    def test_t0_parity_null_reasoning_and_tool_calls(self) -> None:
        base = {"records": [{"id": "p0", "text": "hello", "reasoning": None, "tool_calls": None, "finish_reason": "stop", "completion_tokens": 1}]}
        cand = {"records": [{"id": "p0", "text": "hello", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "completion_tokens": 1}]}
        rep = t0_parity.compare_snapshots(base, cand)
        self.assertTrue(rep["passed"], rep)


if __name__ == "__main__":
    unittest.main()
