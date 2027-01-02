from __future__ import annotations

import ctypes
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import prefixscope
from prefixscope import _backend, pytest_plugin

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "fixtures"

STABLE_SYSTEM_BODY = (
    "You are a deterministic coding agent executing multi-turn verification checks "
    "across a Rust workspace with strict KV-cache stability requirements. "
) * 85


class _MockAnthropicServer:
    """Local loopback mock Anthropic SSE server tracking wire-exact prefix cache hits."""

    def __init__(self) -> None:
        self.received_bodies: list[bytes] = []
        self.seen_prefixes: set[bytes] = set()
        self._lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))

                # Compute wire-exact bytes for `tools` + `system` in Anthropic prefix order.
                prefix_wire = json.dumps(
                    {
                        "tools": payload.get("tools"),
                        "system": payload.get("system"),
                    },
                    separators=(",", ":"),
                ).encode("utf-8")

                with server_ref._lock:
                    server_ref.received_bodies.append(raw)
                    hit = prefix_wire in server_ref.seen_prefixes
                    server_ref.seen_prefixes.add(prefix_wire)

                prefix_tokens = max(1200, len(prefix_wire) // 4)
                msg_tokens = max(40, len(json.dumps(payload.get("messages", []))) // 4)
                if hit:
                    usage = {
                        "input_tokens": msg_tokens,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": prefix_tokens,
                        "output_tokens": 24,
                    }
                else:
                    usage = {
                        "input_tokens": msg_tokens,
                        "cache_creation_input_tokens": prefix_tokens,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 24,
                    }

                sse_chunks = [
                    (
                        "event: message_start\n"
                        f"data: {json.dumps({'type': 'message_start', 'message': {'id': 'msg_mock', 'usage': usage}})}\n\n"
                    ).encode("utf-8"),
                    (
                        "event: content_block_delta\n"
                        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Verified."}}\n\n'
                    ).encode("utf-8"),
                    (
                        "event: message_delta\n"
                        'data: {"type":"message_delta","usage":{"output_tokens":24}}\n\n'
                    ).encode("utf-8"),
                ]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in sse_chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._httpd.server_address
        self.url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


@pytest.fixture
def mock_anthropic() -> Any:
    server = _MockAnthropicServer()
    try:
        yield server
    finally:
        server.close()


def _post_anthropic(base_url: str, payload: dict[str, Any], *, session_id: str = "py-test-sess") -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/messages",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": "sk-ant-secret-live-test-token-99999",
            "x-prefixscope-session": session_id,
        },
    )
    with opener.open(req, timeout=10.0) as resp:
        assert resp.status == 200
        return resp.read().decode("utf-8")


def _tools_order_a() -> list[dict[str, Any]]:
    return [
        {
            "name": "read_file",
            "description": "Read a workspace source file",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        }
    ]


def _tools_order_b() -> list[dict[str, Any]]:
    return [
        {
            "name": "read_file",
            "description": "Read a workspace source file",
            "input_schema": {
                "type": "object",
                "properties": {
                    "end_line": {"type": "integer"},
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        }
    ]


def _make_turn_payload(
    *,
    tools: list[dict[str, Any]],
    clock: str,
    messages: list[dict[str, Any]],
    system_body: str = STABLE_SYSTEM_BODY,
) -> dict[str, Any]:
    return {
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "stream": True,
        "tools": tools,
        "system": [
            {
                "type": "text",
                "text": f"Clock: {clock}\n{system_body}",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": messages,
    }


def test_audit_healthy_anthropic_fixture() -> None:
    res = prefixscope.audit(FIXTURES_DIR / "healthy_anthropic.jsonl")
    assert res.provider == "anthropic"
    assert res.total_turns == 12
    assert res.expected_hit_rate >= 0.90
    assert res.actual_hit_rate is not None and res.actual_hit_rate >= 0.90
    assert res.hit_rate >= 0.90
    assert res.findings() == []
    assert res.wasted_usd == pytest.approx(0.0, abs=1e-6)


def test_audit_busted_mcp_session_fixture() -> None:
    res = prefixscope.audit(FIXTURES_DIR / "busted_mcp_session.jsonl")
    assert res.provider == "anthropic"
    assert res.total_turns == 6
    assert res.expected_hit_rate < 0.75
    assert res.wasted_usd > 0.01

    all_codes = {f.rule_code for f in res.findings()}
    assert {"PS001", "PS002", "PS005"}.issubset(all_codes)

    only_ps002 = res.findings(codes=["PS002"])
    assert len(only_ps002) >= 1
    assert all(f.rule_code == "PS002" for f in only_ps002)

    explanation = res.explain_failures(min_hit_rate=0.80, fail_on=["PS001", "PS002"])
    assert "PS001" in explanation
    assert "PS002" in explanation
    assert "Fix:" in explanation


def test_gate_pass_fail_and_input_validation() -> None:
    ok = prefixscope.gate(
        FIXTURES_DIR / "healthy_anthropic.jsonl",
        min_hit_rate=0.90,
        fail_on=["PS001", "PS002"],
    )
    assert ok.passed is True
    assert ok.reasons == []
    assert ok.hit_rate >= 0.90

    failed = prefixscope.gate(
        FIXTURES_DIR / "busted_mcp_session.jsonl",
        min_hit_rate=0.80,
        fail_on=["PS001", "PS002"],
        max_wasted_usd=0.005,
    )
    assert failed.passed is False
    assert len(failed.reasons) >= 3
    summary = failed.explain_failures()
    assert "GATE FAILED" in summary
    assert "PS001" in summary
    assert "PS002" in summary

    with pytest.raises(ValueError):
        prefixscope.gate(FIXTURES_DIR / "busted_mcp_session.jsonl", fail_on=["PS999"])

    with pytest.raises(ValueError):
        prefixscope.gate(FIXTURES_DIR / "busted_mcp_session.jsonl", min_hit_rate=float("nan"))


def test_live_capture_detects_ps001_and_ps002_against_local_mock(
    mock_anthropic: _MockAnthropicServer,
) -> None:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Turn 0 inspect repository."}]

    with prefixscope.capture(
        provider="anthropic",
        upstream=mock_anthropic.url,
        min_hit_rate=0.80,
        fail_on=["PS001", "PS002"],
    ) as cap:
        # Turn 0: baseline
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_a(), clock="2026-12-30T10:00:00Z", messages=list(msgs)),
        )
        # Turn 1: non-deterministic tool JSON key reordering -> PS002
        msgs.extend(
            [
                {"role": "assistant", "content": "Verified."},
                {"role": "user", "content": "Turn 1 check tools."},
            ]
        )
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_b(), clock="2026-12-30T10:00:00Z", messages=list(msgs)),
        )
        # Turn 2: volatile wall-clock timestamp change in system prompt -> PS001
        msgs.extend(
            [
                {"role": "assistant", "content": "Verified."},
                {"role": "user", "content": "Turn 2 check clock."},
            ]
        )
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_b(), clock="2026-12-30T10:00:45Z", messages=list(msgs)),
        )

    assert cap.total_turns == 3
    assert cap.passed is False
    assert len(cap.findings(codes=["PS002"])) >= 1
    assert len(cap.findings(codes=["PS001"])) >= 1
    assert cap.hit_rate < 0.50
    assert cap.wasted_usd > 0.0
    explanation = cap.explain_failures()
    assert "PS001" in explanation
    assert "PS002" in explanation


def test_live_capture_stabilize_eliminates_ps002_and_redacts_secrets(
    mock_anthropic: _MockAnthropicServer,
    tmp_path: Path,
) -> None:
    def run_drifting_turns(stabilize: bool, trace_name: str) -> prefixscope.CaptureHandle:
        msgs: list[dict[str, Any]] = []
        trace_file = tmp_path / trace_name
        with prefixscope.capture(
            provider="anthropic",
            upstream=mock_anthropic.url,
            stabilize=stabilize,
            min_hit_rate=0.80,
            trace_out=trace_file,
        ) as cap:
            for idx in range(4):
                if idx > 0:
                    msgs.append({"role": "assistant", "content": f"Step {idx - 1} complete."})
                msgs.append({"role": "user", "content": f"Execute verification step {idx}."})
                tools = _tools_order_a() if idx % 2 == 0 else _tools_order_b()
                _post_anthropic(
                    cap.url,
                    _make_turn_payload(
                        tools=tools,
                        clock="2026-12-30T10:00:00Z",
                        messages=list(msgs),
                    ),
                    session_id=f"sess-stab-{stabilize}",
                )
        return cap

    before = run_drifting_turns(stabilize=False, trace_name="before.jsonl")
    after = run_drifting_turns(stabilize=True, trace_name="after.jsonl")

    assert len(before.findings(codes=["PS002"])) >= 3
    assert before.expected_hit_rate < 0.25

    assert after.findings(codes=["PS002"]) == []
    assert after.expected_hit_rate >= 0.85
    assert after.actual_hit_rate is not None and after.actual_hit_rate >= 0.85
    assert after.hit_rate >= 0.85
    assert after.passed is True

    # Verify x-api-key header secret was redacted in the recorded trace file.
    trace_text = (tmp_path / "after.jsonl").read_text(encoding="utf-8")
    assert "sk-ant-secret-live-test-token-99999" not in trace_text
    assert "[REDACTED]" in trace_text


def test_live_capture_hash_only_drops_prompt_text(
    mock_anthropic: _MockAnthropicServer,
    tmp_path: Path,
) -> None:
    canary = "TOP_SECRET_CANARY_PROMPT_TOKEN_847291"
    trace_file = tmp_path / "hash_only.jsonl"
    msgs = [{"role": "user", "content": f"Keep private: {canary}"}]

    with prefixscope.capture(
        provider="anthropic",
        upstream=mock_anthropic.url,
        hash_only=True,
        trace_out=trace_file,
    ) as cap:
        _post_anthropic(
            cap.url,
            _make_turn_payload(
                tools=_tools_order_a(),
                clock="2026-12-30T10:00:00Z",
                messages=list(msgs),
                system_body=f"{canary} {STABLE_SYSTEM_BODY}",
            ),
        )
        msgs.extend(
            [
                {"role": "assistant", "content": "Acknowledged."},
                {"role": "user", "content": "Follow-up turn."},
            ]
        )
        _post_anthropic(
            cap.url,
            _make_turn_payload(
                tools=_tools_order_a(),
                clock="2026-12-30T10:00:00Z",
                messages=list(msgs),
                system_body=f"{canary} {STABLE_SYSTEM_BODY}",
            ),
        )

    assert cap.total_turns == 2
    assert cap.hit_rate >= 0.85
    raw_trace = trace_file.read_text(encoding="utf-8")
    assert canary not in raw_trace
    assert '"hash_only":true' in raw_trace


def test_pytest_fixture_prefixscope_capture_healthy_session(
    prefixscope_capture: Any,
    mock_anthropic: _MockAnthropicServer,
) -> None:
    msgs: list[dict[str, Any]] = []
    with prefixscope_capture(
        provider="anthropic",
        upstream=mock_anthropic.url,
        min_hit_rate=0.85,
        fail_on=["PS001", "PS002", "PS004"],
    ) as cap:
        for idx in range(4):
            if idx > 0:
                msgs.append({"role": "assistant", "content": f"Done {idx - 1}"})
            msgs.append({"role": "user", "content": f"Healthy turn {idx}"})
            _post_anthropic(
                cap.url,
                _make_turn_payload(
                    tools=_tools_order_a(),
                    clock="2026-12-30T10:00:00Z",
                    messages=list(msgs),
                ),
            )

    assert cap.total_turns == 4
    assert cap.hit_rate >= 0.85, cap.explain_failures()
    assert not cap.findings(codes=["PS001", "PS002", "PS004"])
    cap.assert_healthy()


def test_html_report_generation_from_capture_and_fixture(
    mock_anthropic: _MockAnthropicServer,
    tmp_path: Path,
) -> None:
    # 1. Fixture HTML report
    fixture_html = prefixscope.render_report(FIXTURES_DIR / "busted_mcp_session.jsonl")
    assert "<!DOCTYPE html>" in fixture_html
    assert "Prefix Stability Flamegraph" in fixture_html
    assert "PS002" in fixture_html
    assert "D:\\" not in fixture_html
    assert "C:\\" not in fixture_html
    assert "/Users/" not in fixture_html
    assert "https://cdn." not in fixture_html

    # 2. Live capture `.save_report(...)`
    msgs = [{"role": "user", "content": "Generate report test."}]
    with prefixscope.capture(provider="anthropic", upstream=mock_anthropic.url) as cap:
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_a(), clock="2026-12-30T10:00:00Z", messages=list(msgs)),
        )
        msgs.extend(
            [
                {"role": "assistant", "content": "Ok."},
                {"role": "user", "content": "Trigger drift."},
            ]
        )
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_b(), clock="2026-12-30T10:00:00Z", messages=list(msgs)),
        )

    out_html = cap.save_report(tmp_path / "flamegraph.html")
    assert out_html.is_file()
    live_html = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in live_html
    assert "Prefix Stability Flamegraph" in live_html
    assert "PS002" in live_html


def test_stabilize_helper_canonicalizes_tools_preserving_prompt() -> None:
    p1 = {
        "system": "Keep verbatim   spacing!",
        "tools": _tools_order_a(),
        "messages": [{"role": "user", "content": "Hello"}],
    }
    p2 = {
        "system": "Keep verbatim   spacing!",
        "tools": _tools_order_b(),
        "messages": [{"role": "user", "content": "Hello"}],
    }
    s1 = prefixscope.stabilize(p1)
    s2 = prefixscope.stabilize(p2)
    assert json.dumps(s1) == json.dumps(s2)
    assert s1["system"] == "Keep verbatim   spacing!"
    assert s1["messages"] == p1["messages"]


def test_capture_rejects_non_loopback_host_by_default() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        with prefixscope.capture(host="0.0.0.0"):
            pass


# ============================================================================
# Compound Hardening Pass 2 Regression Tests (H1, H2, H3, M1, M2, L1)
# ============================================================================


def _current_process_os_thread_count() -> int:
    """Returns exact OS thread count for the current process without third-party dependencies."""
    pid = os.getpid()
    if sys.platform.startswith("linux"):
        return len(os.listdir("/proc/self/task"))
    if sys.platform == "darwin":
        out = subprocess.check_output(["ps", "-M", "-p", str(pid)], text=True)
        return max(1, len(out.strip().splitlines()) - 1)
    if sys.platform == "win32":
        from ctypes import wintypes

        class THREADENTRY32(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD),
                ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG),
                ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
            ]

        th32cs_snapthread = 0x00000004
        invalid_handle = ctypes.c_void_p(-1).value
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        snap = kernel32.CreateToolhelp32Snapshot(th32cs_snapthread, 0)
        if snap == invalid_handle:
            raise OSError("CreateToolhelp32Snapshot failed")
        try:
            entry = THREADENTRY32()
            entry.dwSize = ctypes.sizeof(THREADENTRY32)
            count = 0
            if kernel32.Thread32First(snap, ctypes.byref(entry)):
                while True:
                    if entry.th32OwnerProcessID == pid:
                        count += 1
                    if not kernel32.Thread32Next(snap, ctypes.byref(entry)):
                        break
            return count
        finally:
            kernel32.CloseHandle(snap)
    return threading.active_count()


def test_h1_capture_stop_reclaims_os_threads_while_handles_stay_referenced(
    mock_anthropic: _MockAnthropicServer,
) -> None:
    # Warm up one capture so one-time process pools stabilize.
    with prefixscope.capture(provider="anthropic", upstream=mock_anthropic.url) as warmup:
        _post_anthropic(
            warmup.url,
            _make_turn_payload(
                tools=_tools_order_a(),
                clock="2026-12-30T10:00:00Z",
                messages=[{"role": "user", "content": "Warmup turn."}],
            ),
        )
    time.sleep(0.05)
    baseline_threads = _current_process_os_thread_count()

    # Keep strong references to all 5 CaptureHandle instances (before GC).
    retained_handles: list[prefixscope.CaptureHandle] = []
    for idx in range(5):
        with prefixscope.capture(provider="anthropic", upstream=mock_anthropic.url) as cap:
            _post_anthropic(
                cap.url,
                _make_turn_payload(
                    tools=_tools_order_a(),
                    clock="2026-12-30T10:00:00Z",
                    messages=[{"role": "user", "content": f"Thread leak check {idx}"}],
                ),
                session_id=f"thread-leak-{idx}",
            )
        retained_handles.append(cap)
        if prefixscope.backend_mode() == "native":
            assert getattr(cap._session, "_session", "sentinel") is None

    time.sleep(0.1)
    after_threads = _current_process_os_thread_count()
    # A 2-worker-thread-per-session Tokio leak would add >= 10 OS threads across 5 retained handles.
    assert len(retained_handles) == 5
    assert after_threads - baseline_threads <= 3, (
        f"OS thread count grew from {baseline_threads} to {after_threads} across 5 stopped captures"
    )


def test_h2_capture_and_assert_healthy_shared_input_validation(
    mock_anthropic: _MockAnthropicServer,
) -> None:
    # String `fail_on` splits on comma rather than iterating individual characters.
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Turn 0"}]
    with prefixscope.capture(
        provider="anthropic",
        upstream=mock_anthropic.url,
        fail_on="PS001,PS002",
    ) as cap:
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_a(), clock="2026-12-30T10:00:00Z", messages=list(msgs)),
        )
        msgs.extend([{"role": "assistant", "content": "Ok"}, {"role": "user", "content": "Turn 1"}])
        _post_anthropic(
            cap.url,
            _make_turn_payload(tools=_tools_order_a(), clock="2026-12-30T10:00:45Z", messages=list(msgs)),
        )

    assert cap.passed is False
    with pytest.raises(AssertionError, match="PS001"):
        cap.assert_healthy(fail_on="PS001")

    # assert_healthy rejects invalid thresholds and unknown rule codes with ValueError.
    with pytest.raises(ValueError):
        cap.assert_healthy(fail_on="PS999")
    with pytest.raises(ValueError):
        cap.assert_healthy(min_hit_rate=float("nan"))
    with pytest.raises(ValueError):
        cap.assert_healthy(min_hit_rate=1.2)
    with pytest.raises(ValueError):
        cap.assert_healthy(max_wasted_usd=-0.1)
    with pytest.raises(ValueError):
        cap.assert_healthy(max_wasted_usd=float("inf"))

    # capture() rejects invalid numeric bounds, kv_block_size, rules, and providers eagerly.
    for kwargs in [
        {"min_hit_rate": float("nan")},
        {"min_hit_rate": float("inf")},
        {"min_hit_rate": -0.01},
        {"min_hit_rate": 1.01},
        {"max_wasted_usd": float("nan")},
        {"max_wasted_usd": float("inf")},
        {"max_wasted_usd": -0.01},
        {"kv_block_size": 0},
        {"kv_block_size": -8},
        {"fail_on": "PS999"},
        {"fail_on": ["PS001", "PS999"]},
        {"provider": "not_a_provider"},
    ]:
        with pytest.raises(ValueError):
            prefixscope.capture(**kwargs)  # type: ignore[arg-type]


def test_h3_l1_provider_and_rule_validation_parity_across_backends() -> None:
    fixture = FIXTURES_DIR / "busted_mcp_session.jsonl"
    codex = FIXTURES_DIR / "codex_sample.jsonl"

    rules = prefixscope.valid_rule_codes()
    assert {
        "PS001",
        "PS002",
        "PS003",
        "PS004",
        "PS005",
        "PS006",
        "PS007",
        "PS008",
        "PS011",
        "PS012",
        "PS013",
    }.issubset(set(rules))
    assert (
        prefixscope.gate(
            FIXTURES_DIR / "healthy_anthropic.jsonl",
            min_hit_rate=0.90,
            fail_on=["PS011", "PS012", "PS013"],
        ).passed
        is True
    )
    providers = prefixscope.valid_providers()
    assert {"auto", "anthropic", "openai", "gemini", "vllm", "sglang"}.issubset(set(providers))

    # Unknown provider raises ValueError across every public entry point in both native and CLI fallback.
    with pytest.raises(ValueError):
        prefixscope.audit(fixture, provider="not_a_provider")
    with pytest.raises(ValueError):
        prefixscope.gate(fixture, provider="not_a_provider")
    with pytest.raises(ValueError):
        prefixscope.render_report(fixture, provider="not_a_provider")
    with pytest.raises(ValueError):
        prefixscope.capture(provider="not_a_provider")

    # Unknown rule code raises ValueError in both string and list forms.
    with pytest.raises(ValueError):
        prefixscope.gate(fixture, fail_on=["PS999"])
    with pytest.raises(ValueError):
        prefixscope.gate(fixture, fail_on="PS999")

    # L1 parity: `sglang` alias works identically in both native and CLI fallback.
    sglang_res = prefixscope.audit(codex, provider="sglang", kv_block_size=64)
    assert sglang_res.provider == "vllm"
    assert sglang_res.total_turns > 0

    # Direct boundary verification: native PyO3 module OR CLI exit-code-2 mapping.
    if _backend._native_mod is not None:
        assert tuple(_backend._native_mod.valid_rule_codes()) == rules
        assert tuple(_backend._native_mod.valid_providers()) == providers
        with pytest.raises(ValueError):
            _backend._native_mod.audit_paths_json([str(fixture)], "not_a_provider", 16)
        with pytest.raises(ValueError):
            _backend._native_mod.gate_paths_json([str(fixture)], 0.8, None, None, "not_a_provider", 16)
        with pytest.raises(ValueError):
            _backend._native_mod.render_report_html([str(fixture)], "not_a_provider", 16)
        with pytest.raises(ValueError):
            _backend._native_mod.start_capture_proxy(
                None, False, False, False, None, "127.0.0.1", 0, False, "not_a_provider"
            )
    else:
        with pytest.raises(ValueError):
            _backend._run_cli(["audit", str(fixture), "--provider", "not_a_provider"])
        with pytest.raises(ValueError):
            _backend._run_cli(["gate", str(fixture), "--fail-on", "PS999"])


def test_m1_error_messages_scrub_secrets_in_host_and_trace_out(tmp_path: Path) -> None:
    secret = "sk-ant-api03-SUPERSECRETLEAK9999"

    # 1. Secret embedded in non-loopback host
    with pytest.raises(ValueError) as exc_host:
        with prefixscope.capture(host=secret):
            pass
    assert secret not in str(exc_host.value)
    assert "[REDACTED]" in str(exc_host.value)

    # 2. Secret embedded in failing trace_out path (directory cannot be opened as a trace file)
    bad_trace_dir = tmp_path / secret
    bad_trace_dir.mkdir()
    with pytest.raises(RuntimeError) as exc_trace:
        with prefixscope.capture(trace_out=bad_trace_dir):
            pass
    assert secret not in str(exc_trace.value)
    assert "[REDACTED]" in str(exc_trace.value)

    # 3. Direct native PyO3 boundary check when native extension is loaded
    if _backend._native_mod is not None:
        with pytest.raises(ValueError) as exc_native_host:
            _backend._native_mod.start_capture_proxy(
                None, False, False, False, None, secret, 0, False, None
            )
        assert secret not in str(exc_native_host.value)
        assert "[REDACTED]" in str(exc_native_host.value)

        with pytest.raises(RuntimeError) as exc_native_trace:
            _backend._native_mod.start_capture_proxy(
                None, False, False, False, str(bad_trace_dir), "127.0.0.1", 0, False, None
            )
        assert secret not in str(exc_native_trace.value)
        assert "[REDACTED]" in str(exc_native_trace.value)


def test_m2_wait_for_health_timeout_terminates_kills_and_closes_stderr() -> None:
    class _FakeStderr(io.StringIO):
        def __init__(self) -> None:
            super().__init__("fake stderr")
            self.closed_flag = False

        def close(self) -> None:
            self.closed_flag = True
            super().close()

    class _StubProc:
        def __init__(self) -> None:
            self.stderr = _FakeStderr()
            self.terminated = False
            self.killed = False
            self.wait_calls = 0

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired(cmd="prefixscope", timeout=timeout or 2.0)
            return -9

        def kill(self) -> None:
            self.killed = True

    stub = _StubProc()
    # Port 9 (discard) or closed loopback port forces health probe timeout quickly.
    with pytest.raises(RuntimeError, match="Timed out waiting for prefixscope proxy"):
        _backend._wait_for_health("http://127.0.0.1:1", stub, timeout_s=0.05)  # type: ignore[arg-type]

    assert stub.terminated is True
    assert stub.killed is True
    assert stub.wait_calls == 2
    assert stub.stderr.closed_flag is True


def test_m2_pytest_fixture_stops_all_handles_even_when_first_stop_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeHandle:
        def __init__(self, name: str, should_fail: bool) -> None:
            self._name = name
            self._should_fail = should_fail
            self.total_turns = 0

        def stop(self) -> None:
            events.append(f"stop:{self._name}")
            if self._should_fail:
                raise RuntimeError(f"boom:{self._name}")

    created_iter = iter([_FakeHandle("first", True), _FakeHandle("second", False)])
    monkeypatch.setattr(pytest_plugin, "capture", lambda **kwargs: next(created_iter))

    class _FakeConfig:
        def getoption(self, name: str) -> None:
            return None

    class _FakeNode:
        name = "test_teardown_isolation"

        def get_closest_marker(self, name: str) -> None:
            return None

    class _FakeRequest:
        config = _FakeConfig()
        node = _FakeNode()

    fixture_fn = getattr(pytest_plugin.prefixscope_capture, "__wrapped__", None)
    if fixture_fn is None:
        fixture_fn = pytest_plugin.prefixscope_capture._fixture_function  # type: ignore[attr-defined]
    gen = fixture_fn(_FakeRequest())
    factory = next(gen)
    factory()
    factory()

    with pytest.raises(RuntimeError, match="boom:first"):
        next(gen)

    assert events == ["stop:first", "stop:second"]
