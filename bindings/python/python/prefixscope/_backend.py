from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional

_FORCE_CLI = os.environ.get("PREFIXSCOPE_FORCE_CLI", "").strip().lower() in {"1", "true", "yes"}

try:
    if _FORCE_CLI:
        raise ImportError("PREFIXSCOPE_FORCE_CLI enabled")
    from . import _native as _native_mod  # type: ignore[attr-defined]
except ImportError:
    _native_mod = None

# Fallback constants used ONLY when running in CLI-fallback mode (`_native_mod is None`).
_FALLBACK_RULE_CODES: tuple[str, ...] = (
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
)
_FALLBACK_PROVIDERS: tuple[str, ...] = (
    "auto",
    "anthropic",
    "openai",
    "gemini",
    "vllm",
    "sglang",
)

_QUERY_SECRET_RE = re.compile(
    r"""([?&](?:key|api_key|apikey|x-api-key|x_api_key|token|access_token|secret|auth|password)=)[^&\s"'<>]+""",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"""\b((?:x-api-key|x_api_key|api_key|apikey|access_token|auth_token|client_secret)\s*=\s*)[^\s&"',;)}\]<>]+""",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)
_BASIC_RE = re.compile(r"\bBasic\s+[A-Za-z0-9+/=]{4,}", re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(
    r"(?:"
    r"sk-ant-[A-Za-z0-9_\-]{6,}"
    r"|sk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_\-]{8,}"
    r"|AIza[0-9A-Za-z_\-]{10,}"
    r"|gh[pousr]_[A-Za-z0-9]{8,}"
    r"|github_pat_[A-Za-z0-9_]{10,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r")"
)


def _scrub_secrets(text: str) -> str:
    """Redacts API keys, Bearer/Basic credentials, and sensitive query/kv params from error text."""
    if not text:
        return text
    text = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    text = _KV_SECRET_RE.sub(r"\1[REDACTED]", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _BASIC_RE.sub("Basic [REDACTED]", text)
    text = _SECRET_TOKEN_RE.sub("[REDACTED]", text)
    return text


def backend_mode() -> str:
    """Returns `'native'` when compiled PyO3 extension is active, else `'cli-fallback'`."""
    return "native" if _native_mod is not None else "cli-fallback"


def valid_rule_codes() -> tuple[str, ...]:
    """Returns all registered cache-bust detection rule codes."""
    if _native_mod is not None:
        return tuple(_native_mod.valid_rule_codes())
    return _FALLBACK_RULE_CODES


def valid_providers() -> tuple[str, ...]:
    """Returns all accepted provider identifiers."""
    if _native_mod is not None:
        return tuple(_native_mod.valid_providers())
    return _FALLBACK_PROVIDERS


def validate_fail_on(fail_on: Optional[str | Iterable[str]]) -> list[str]:
    """Parses and validates `fail_on` rule codes (comma-separated string or iterable)."""
    if fail_on is None:
        return []
    if isinstance(fail_on, str):
        raw_codes: Iterable[str] = fail_on.split(",")
    else:
        raw_codes = [str(c) for c in fail_on]

    allowed = valid_rule_codes()
    allowed_set = set(allowed)
    normalized: list[str] = []
    for raw in raw_codes:
        code = raw.strip().upper()
        if not code:
            continue
        if code not in allowed_set:
            raise ValueError(
                _scrub_secrets(
                    f"unknown rule code `{code}` in fail_on (valid: {', '.join(allowed)})"
                )
            )
        normalized.append(code)
    return normalized


def validate_options(
    *,
    provider: Optional[str] = None,
    kv_block_size: Optional[int] = None,
    min_hit_rate: Optional[float] = None,
    max_wasted_usd: Optional[float] = None,
    fail_on: Optional[str | Iterable[str]] = None,
) -> tuple[str, int, Optional[float], Optional[float], list[str]]:
    """Shared input validator for capture(), assert_healthy(), gate(), audit(), and render_report()."""
    norm_provider = "auto"
    if provider is not None:
        if not isinstance(provider, str):
            raise ValueError("provider must be a string")
        norm_provider = provider.strip().lower()
        allowed_providers = valid_providers()
        if norm_provider not in allowed_providers:
            raise ValueError(
                _scrub_secrets(
                    f"unknown provider `{provider}` (valid providers: {', '.join(allowed_providers)})"
                )
            )

    norm_kv_block_size = 16
    if kv_block_size is not None:
        if isinstance(kv_block_size, bool) or not isinstance(kv_block_size, int) or kv_block_size < 1:
            raise ValueError(f"kv_block_size must be an integer >= 1 (got {kv_block_size!r})")
        norm_kv_block_size = kv_block_size

    norm_min_hit_rate: Optional[float] = None
    if min_hit_rate is not None:
        if isinstance(min_hit_rate, bool) or not isinstance(min_hit_rate, (int, float)):
            raise ValueError(
                f"min_hit_rate must be a finite number in 0.0..=1.0 (got {min_hit_rate!r})"
            )
        val = float(min_hit_rate)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(
                f"min_hit_rate must be a finite number in 0.0..=1.0 (got {min_hit_rate})"
            )
        norm_min_hit_rate = val

    norm_max_wasted_usd: Optional[float] = None
    if max_wasted_usd is not None:
        if isinstance(max_wasted_usd, bool) or not isinstance(max_wasted_usd, (int, float)):
            raise ValueError(
                f"max_wasted_usd must be a finite non-negative number (got {max_wasted_usd!r})"
            )
        val = float(max_wasted_usd)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"max_wasted_usd must be a finite non-negative number (got {max_wasted_usd})"
            )
        norm_max_wasted_usd = val

    norm_fail_on = validate_fail_on(fail_on)
    return norm_provider, norm_kv_block_size, norm_min_hit_rate, norm_max_wasted_usd, norm_fail_on


def normalize_paths(paths: str | Path | Iterable[str | Path]) -> list[str]:
    if isinstance(paths, (str, Path)):
        result = [str(paths)]
    else:
        result = [str(p) for p in paths]
    if not result:
        raise ValueError("paths must contain at least one file or directory path")
    return result


def _is_loopback_host(host: str) -> bool:
    trimmed = host.strip().strip("[]")
    if trimmed.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(trimmed).is_loopback
    except ValueError:
        return False


def _locate_cli_binary() -> str:
    env_bin = os.environ.get("PREFIXSCOPE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    exe_name = "prefixscope.exe" if os.name == "nt" else "prefixscope"
    here = Path(__file__).resolve()
    search_roots = list(here.parents)[:7] + [Path.cwd().resolve()]
    for root in search_roots:
        for profile in ("release", "debug"):
            candidate = root / "target" / profile / exe_name
            if candidate.is_file():
                return str(candidate)

    found = shutil.which("prefixscope")
    if found:
        return found

    raise FileNotFoundError(
        "Could not locate native `_native` PyO3 extension or `prefixscope` CLI binary. "
        "Build with `cargo build --release -p prefixscope-cli` or `maturin develop`, "
        "or set PREFIXSCOPE_BIN."
    )


def _run_cli(args: list[str], *, allowed_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    binary = _locate_cli_binary()
    proc = subprocess.run(
        [binary, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode not in allowed_codes:
        raw_msg = (proc.stderr or proc.stdout or f"prefixscope exited with code {proc.returncode}").strip()
        msg = _scrub_secrets(raw_msg)
        lower_msg = msg.lower()
        if proc.returncode == 2 and (
            "must be" in lower_msg
            or "unknown rule code" in lower_msg
            or "unknown provider" in lower_msg
            or "no parseable llm turns" in lower_msg
            or "refusing to bind" in lower_msg
            or "invalid value" in lower_msg
            or "possible values" in lower_msg
        ):
            raise ValueError(msg)
        raise RuntimeError(msg)
    return proc


def audit_paths(
    paths: list[str],
    *,
    provider: str = "auto",
    kv_block_size: int = 16,
) -> dict[str, Any]:
    norm_provider, norm_kv_block_size, _, _, _ = validate_options(
        provider=provider,
        kv_block_size=kv_block_size,
    )

    if _native_mod is not None:
        raw_json = _native_mod.audit_paths_json(paths, norm_provider, int(norm_kv_block_size))
        return json.loads(raw_json)

    proc = _run_cli(
        [
            "audit",
            "--format",
            "json",
            "--provider",
            norm_provider,
            "--kv-block-size",
            str(norm_kv_block_size),
            "--",
            *paths,
        ]
    )
    return json.loads(proc.stdout)


def gate_paths(
    paths: list[str],
    *,
    min_hit_rate: float = 0.80,
    fail_on: Optional[str | Iterable[str]] = None,
    max_wasted_usd: Optional[float] = None,
    provider: str = "auto",
    kv_block_size: int = 16,
) -> dict[str, Any]:
    norm_provider, norm_kv_block_size, norm_min_hit_rate, norm_max_wasted_usd, normalized_codes = (
        validate_options(
            provider=provider,
            kv_block_size=kv_block_size,
            min_hit_rate=min_hit_rate,
            max_wasted_usd=max_wasted_usd,
            fail_on=fail_on,
        )
    )
    assert norm_min_hit_rate is not None

    if _native_mod is not None:
        raw_json = _native_mod.gate_paths_json(
            paths,
            float(norm_min_hit_rate),
            normalized_codes,
            float(norm_max_wasted_usd) if norm_max_wasted_usd is not None else None,
            norm_provider,
            int(norm_kv_block_size),
        )
        return json.loads(raw_json)

    args = [
        "gate",
        "--min-hit-rate",
        str(norm_min_hit_rate),
        "--format",
        "json",
        "--provider",
        norm_provider,
        "--kv-block-size",
        str(norm_kv_block_size),
    ]
    if normalized_codes:
        args.extend(["--fail-on", ",".join(normalized_codes)])
    if norm_max_wasted_usd is not None:
        args.extend(["--max-wasted-usd", str(norm_max_wasted_usd)])
    args.extend(["--", *paths])

    proc = _run_cli(args, allowed_codes=(0, 1))
    return json.loads(proc.stdout)


def render_report_html(
    paths: list[str],
    *,
    provider: str = "auto",
    kv_block_size: int = 16,
) -> str:
    norm_provider, norm_kv_block_size, _, _, _ = validate_options(
        provider=provider,
        kv_block_size=kv_block_size,
    )

    if _native_mod is not None:
        return str(_native_mod.render_report_html(paths, norm_provider, int(norm_kv_block_size)))

    with tempfile.TemporaryDirectory(prefix="prefixscope-html-") as tmpdir:
        out_html = Path(tmpdir) / "report.html"
        _run_cli(
            [
                "report",
                "--out",
                str(out_html),
                "--provider",
                norm_provider,
                "--kv-block-size",
                str(norm_kv_block_size),
                "--",
                *paths,
            ]
        )
        return out_html.read_text(encoding="utf-8")


def render_session_html(session_report: dict[str, Any], trace_path: Optional[str] = None) -> str:
    if _native_mod is not None:
        return str(_native_mod.render_session_html_json(json.dumps(session_report), trace_path))
    raise RuntimeError(
        "render_session_html requires either a recorded trace file path or native PyO3 extension"
    )


def _canonicalize_value_py(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _canonicalize_value_py(value[k]) for k in sorted(value.keys())}
    if isinstance(value, list):
        return [_canonicalize_value_py(item) for item in value]
    return value


def _tool_sort_key(tool: Any) -> str:
    if isinstance(tool, dict):
        if isinstance(tool.get("name"), str):
            return tool["name"]
        fn = tool.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
    return json.dumps(tool, sort_keys=True, separators=(",", ":"))


def stabilize_payload(payload: dict[str, Any], *, sort_tools: bool = False) -> dict[str, Any]:
    if _native_mod is not None:
        raw = _native_mod.stabilize_json(json.dumps(payload), bool(sort_tools))
        return json.loads(raw)

    out = dict(payload)
    if "tools" in out:
        tools = _canonicalize_value_py(out["tools"])
        if sort_tools and isinstance(tools, list):
            has_cache_control = any(
                isinstance(item, dict) and "cache_control" in item for item in tools
            )
            if not has_cache_control:
                tools = sorted(tools, key=_tool_sort_key)
        out["tools"] = tools
    return out


class ProxyBackendSession:
    """Uniform interface over either the PyO3 in-process proxy or CLI subprocess fallback."""

    def __init__(self, url: str, trace_path: Optional[Path]) -> None:
        self.url = url
        self.trace_path = trace_path

    def snapshot_dict(self, *, provider: str = "auto", kv_block_size: int = 16) -> Optional[dict[str, Any]]:
        raise NotImplementedError

    def stop_and_collect(
        self, *, provider: str = "auto", kv_block_size: int = 16
    ) -> Optional[dict[str, Any]]:
        raise NotImplementedError


class _NativeProxySession(ProxyBackendSession):
    def __init__(self, native_session: Any, trace_path: Optional[Path]) -> None:
        super().__init__(url=str(native_session.url), trace_path=trace_path)
        self._session: Any = native_session
        self._stopped = False

    def snapshot_dict(self, *, provider: str = "auto", kv_block_size: int = 16) -> Optional[dict[str, Any]]:
        if self._stopped or self._session is None:
            return None
        if (
            (provider != "auto" or kv_block_size != 16)
            and self.trace_path is not None
            and self.trace_path.is_file()
            and self.trace_path.stat().st_size > 0
        ):
            return audit_paths([str(self.trace_path)], provider=provider, kv_block_size=kv_block_size)
        raw = self._session.snapshot_sessions_json()
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None

    def stop_and_collect(
        self, *, provider: str = "auto", kv_block_size: int = 16
    ) -> Optional[dict[str, Any]]:
        if self._stopped or self._session is None:
            return None
        self._stopped = True
        session = self._session
        try:
            raw = session.stop()
        finally:
            self._session = None
        if (
            (provider != "auto" or kv_block_size != 16)
            and self.trace_path is not None
            and self.trace_path.is_file()
            and self.trace_path.stat().st_size > 0
        ):
            return audit_paths([str(self.trace_path)], provider=provider, kv_block_size=kv_block_size)
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None


def _pick_free_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        raise RuntimeError(_scrub_secrets(f"failed to bind local port on host `{host}`: {exc}")) from None


def _wait_for_health(url: str, proc: subprocess.Popen[str], timeout_s: float = 5.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    health_url = f"{url}/_prefixscope/health"
    deadline = time.monotonic() + timeout_s
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            stderr = ""
            if proc.stderr is not None:
                try:
                    stderr = proc.stderr.read()
                finally:
                    proc.stderr.close()
            raise RuntimeError(
                _scrub_secrets(f"prefixscope proxy exited early with code {rc}: {stderr.strip()}")
            )
        try:
            with opener.open(health_url, timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
        time.sleep(0.02)

    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    finally:
        if proc.stderr is not None:
            proc.stderr.close()
    raise RuntimeError(
        _scrub_secrets(f"Timed out waiting for prefixscope proxy at {health_url}: {last_err}")
    )


class _CliProxySession(ProxyBackendSession):
    def __init__(
        self,
        proc: subprocess.Popen[str],
        url: str,
        trace_path: Path,
    ) -> None:
        super().__init__(url=url, trace_path=trace_path)
        self._proc = proc
        self._stopped = False

    def snapshot_dict(self, *, provider: str = "auto", kv_block_size: int = 16) -> Optional[dict[str, Any]]:
        if self.trace_path is None or not self.trace_path.is_file() or self.trace_path.stat().st_size == 0:
            return None
        return audit_paths([str(self.trace_path)], provider=provider, kv_block_size=kv_block_size)

    def stop_and_collect(
        self, *, provider: str = "auto", kv_block_size: int = 16
    ) -> Optional[dict[str, Any]]:
        if not self._stopped:
            self._stopped = True
            # Brief grace period ensures any in-flight local socket close finishes flushing.
            time.sleep(0.03)
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            if self._proc.stderr is not None:
                self._proc.stderr.close()

        if self.trace_path is None or not self.trace_path.is_file() or self.trace_path.stat().st_size == 0:
            return None
        return audit_paths([str(self.trace_path)], provider=provider, kv_block_size=kv_block_size)


def start_proxy_session(
    *,
    provider: str = "auto",
    upstream: Optional[str] = None,
    stabilize: bool = False,
    sort_tools: bool = False,
    hash_only: bool = False,
    trace_out: Optional[Path] = None,
    host: str = "127.0.0.1",
    port: int = 0,
    allow_non_loopback: bool = False,
) -> ProxyBackendSession:
    norm_provider, _, _, _, _ = validate_options(provider=provider)

    if not _is_loopback_host(host) and not allow_non_loopback:
        raise ValueError(
            _scrub_secrets(
                f"refusing to bind proxy on non-loopback host `{host}` without allow_non_loopback=True"
            )
        )

    if _native_mod is not None:
        native = _native_mod.start_capture_proxy(
            upstream,
            bool(stabilize),
            bool(sort_tools),
            bool(hash_only),
            str(trace_out) if trace_out is not None else None,
            host,
            int(port),
            bool(allow_non_loopback),
            norm_provider,
        )
        return _NativeProxySession(native, trace_out)

    if trace_out is None:
        raise ValueError("CLI fallback proxy requires a trace_out path")

    binary = _locate_cli_binary()
    chosen_port = int(port) if port else _pick_free_port(host)
    args = [
        binary,
        "proxy",
        "--host",
        host,
        "--port",
        str(chosen_port),
        "--out",
        str(trace_out),
    ]
    if allow_non_loopback:
        args.append("--allow-non-loopback")
    if upstream:
        args.extend(["--upstream", upstream])
    if stabilize:
        args.append("--stabilize")
    if sort_tools:
        args.append("--sort-tools")
    if hash_only:
        args.append("--hash-only")

    proc = subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    host_display = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"http://{host_display}:{chosen_port}"
    _wait_for_health(url, proc)
    return _CliProxySession(proc, url, trace_out)
