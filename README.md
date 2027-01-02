# prefixscope

**Wireshark, flamegraph, and CI regression gate for LLM prompt KV-cache in multi-turn AI agents.**

[![CI](https://github.com/FaqihMSY/prefixscope/actions/workflows/ci.yml/badge.svg)](https://github.com/FaqihMSY/prefixscope/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/FaqihMSY/prefixscope)](https://github.com/FaqihMSY/prefixscope/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust: 1.85+ (Edition 2024)](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](Cargo.toml)
[![Python: 3.10+ (PyO3)](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](bindings/python/pyproject.toml)

Multi-turn coding and MCP agents spend **80–95%** of their input tokens on repeated prompt prefixes (`tools`, `system`, and prior `messages`). One unstable byte early in the prefix — a wall-clock timestamp in `system`, non-deterministic JSON key order from an MCP server in `tools`, or an in-place edit to an earlier `tool_result` — silently invalidates downstream KV-cache blocks, multiplying API spend 2×–5× and degrading time-to-first-token (TTFT).

`prefixscope` is a local-first **Rust CLI + PyO3 `pytest` plugin + GitHub Action** that pinpoints the exact **byte offset**, **token offset**, **JSON path**, and **root-cause rule (`PS001`–`PS008`, `PS011`–`PS013`)** breaking your prompt cache — and blocks cache-busting PRs in CI before they ship.

- **100% local-first, zero telemetry:** never sends prompts to any third-party service.
- **Zero `unsafe` in Rust workspace** (`unsafe_code = "forbid"`).
- **Privacy by default:** automatic redaction of `Authorization`, `x-api-key`, `api-key`, `Cookie`, and token patterns, plus `--hash-only` mode storing zero prompt text.

![PrefixScope Prefix Stability Flamegraph](docs/assets/flamegraph-preview.png)

---

## 10-Second Quickstart

### 1. Transparent Streaming Proxy + `--stabilize`

Point any SDK or agent (`ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`, Gemini, vLLM/SGLang) at the local proxy:

```bash
# Inspect live multi-turn traffic and record a redacted trace
prefixscope proxy --port 8787 --out session.prefixscope.jsonl

# Fix non-deterministic MCP tool JSON key ordering on the fly (zero agent code changes)
prefixscope proxy --port 8787 --stabilize --out stabilized.prefixscope.jsonl

# Enterprise zero-prompt-storage mode (stores SHA-256 block & item hashes only)
prefixscope proxy --port 8787 --hash-only --out hashes.prefixscope.jsonl
```

### 2. Offline Parallel Audit (`prefixscope`, Claude Code, Codex CLI, OpenCode)

```bash
prefixscope audit fixtures/busted_mcp_session.jsonl
prefixscope audit ~/.claude/projects/ ~/.codex/sessions/
```

### 3. CI Regression Gate (Terminal, JSON, SARIF 2.1.0, Markdown PR Comment)

```bash
# Exit 0 on healthy sessions, exit 1 on cache regressions, exit 2 on invalid input
prefixscope gate fixtures/healthy_anthropic.jsonl --min-hit-rate 0.90
prefixscope gate fixtures/busted_mcp_session.jsonl \
  --min-hit-rate 0.80 \
  --fail-on PS001,PS002 \
  --max-wasted-usd 0.01 \
  --format sarif > prefixscope.sarif
```

### 4. Standalone Zero-CDN HTML Prefix Stability Flamegraph

```bash
prefixscope report fixtures/busted_mcp_session.jsonl --out report.html
```

Opens directly in any browser with no server and no external CDN requests: green blocks show surviving KV-cache prefixes, red markers highlight the exact first divergence and JSON path, and yellow bars show newly appended tail tokens.

### 5. Python `pytest` Regression Gate (`PyO3` + `pytest11`)

```python
import prefixscope

def test_agent_keeps_kv_cache(prefixscope_capture):
    with prefixscope_capture(provider="anthropic", min_hit_rate=0.85, fail_on=["PS001", "PS002"]) as cap:
        run_multi_turn_agent(base_url=cap.url, turns=6)

    assert cap.hit_rate >= 0.85, cap.explain_failures()
    assert not cap.findings(codes=["PS001", "PS002", "PS004"])
    cap.save_report("artifacts/agent-cache-flamegraph.html")
```

### 6. Composite GitHub Action

```yaml
- name: KV-Cache Regression Gate
  uses: FaqihMSY/prefixscope/action@v0.1.0
  with:
    paths: "traces/"
    min-hit-rate: "0.85"
    fail-on: "PS001,PS002,PS004,PS005"
    max-wasted-usd: "0.05"
    upload-sarif: "true"
    comment-pr: "true"
```

---

## Detection Rules (`PS001`–`PS008`, `PS011`–`PS013`)

Every finding reports the exact diverging `json_path`, token offset, estimated wasted tokens, and concrete fix:

| Code | Rule Name | Severity | What It Detects |
|---|---|---|---|
| `PS001` | `volatile-timestamp-in-prefix` | Error | Wall-clock timestamps, dates, Unix epochs, or UUIDs mutating inside `system` or early `messages` (filters out MAC/IPv6 false positives). |
| `PS002` | `nondeterministic-tool-ordering` | Error | Non-deterministic JSON object key order or array permutation inside `tools` (common across MCP servers; auto-fixable via `--stabilize`). |
| `PS003` | `mid-session-tool-mutation` | Error | Tools added, removed, or schema-edited mid-session, shifting all downstream prefix blocks. |
| `PS004` | `dynamic-context-prepended-to-system` | Error | Dynamic RAG chunks, memory, or open-file state prepended/mutated inside `system` instead of appended to the tail of `messages`. |
| `PS005` | `historical-message-mutation` | Error | Earlier message or `tool_result` edited in place (e.g. `pending` → `completed`) instead of appending a new turn (works in `--hash-only` via per-item hashes). |
| `PS006` | `cache-ttl-expired` | Warning | Inter-turn idle gap exceeded provider cache TTL (including mixed 5m / 1h Anthropic breakpoints) when no actual cache hit occurred. |
| `PS007` | `cache-breakpoint-misaligned` | Warning | Explicit `cache_control` breakpoint placed below model minimum tokens (1,024 / 2,048 / 4,096) or exceeding maximum breakpoint count (4 on Anthropic). |
| `PS008` | `destructive-history-compaction` | Error | Sliding-window eviction, head truncation, or summary overwrite destroying the start of conversation history instead of append-only handoff (works in `--hash-only`). |
| `PS011` | `mid-session-model-switch` | Warning | Consecutive turns switch models within the same session. |
| `PS012` | `unsorted-system-list` | Error | Identical system prompt lines are serialized in a different order. |
| `PS013` | `volatile-cache-routing-key` | Error | Cache routing key or salt rotates across consecutive requests. |

---

## Provider KV Block-Boundary Models

Blind string diffs miscalculate real cache survival. `prefixscope-providers` models each provider's actual KV-cache hierarchy and alignment:

| Provider (`--provider`) | Prefix Segment Order | Min Cacheable Tokens | Block Alignment / Breakpoints | TTL Model | Usage Fields Parsed |
|---|---|---|---|---|---|
| `anthropic` | `tools` → `system` → `messages` | 1,024 (Sonnet) · 2,048 (Haiku 3.5) · 4,096 (Opus 4.5+ / Haiku 4.5+) | Up to **4 explicit** `cache_control` breakpoints (`cache_control` stripped from diff segments) | 5m ephemeral (`300s`) or 1h (`3600s`) per breakpoint | `cache_read_input_tokens`, `cache_creation_input_tokens` (JSON + SSE) |
| `openai` | `tools` → leading `system`/`developer` → `messages` (or `tools` → `instructions` → `input` for Responses API) | 1,024 | Automatic **128-token** block increments | 5m (`300s`) or `24h` (`prompt_cache_retention`) | `prompt_tokens_details.cached_tokens`, `input_tokens_details.cached_tokens` |
| `gemini` | `systemInstruction` → `tools` → `contents` | 1,024 (Flash) · 2,048 (Pro) | Automatic implicit prefix caching (also extracts model from `/models/<model>:`) | 5m (`300s`) | `usageMetadata.cachedContentTokenCount` (JSON + SSE + JSON array stream) |
| `vllm` / `sglang` | OpenAI-compatible `tools` → `system` → `messages` | Configurable `--kv-block-size` (default `16`, common `64`) | Page-aligned KV blocks (`N * kv_block_size`) for APC / RadixAttention | LRU HBM eviction (no fixed TTL) | `prompt_tokens_details.cached_tokens` |

**Built-in Offline Trace Adapters (`crates/prefixscope-harnesses`):**
- `prefixscope-jsonl` (`prefixscope-trace-v1` full and `--hash-only` traces, parallel byte-chunk parser)
- `claude-code` (Claude Code session JSONL with sidechain isolation & summary compaction handling)
- `codex` (Codex CLI rollout JSONL)
- `opencode` (OpenCode JSONL & single-document JSON exports)

---

## Verified Benchmarks

Measured locally on **Windows 11 (AMD64)**, **12th Gen Intel Core i5-12500H (16 logical CPUs)**, `rustc 1.101.0`, release build (`lto = "thin"`, `codegen-units = 1`). Reproduce with `python benchmarks/run_benchmarks.py --size-mb 25` — see full output in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

### Engine Throughput & Streaming Proxy Overhead

We explicitly separate the **full-request JSON workload** (raw JSON parsing + tokenization + recursive diff + all 8 rules with real busts) from the pre-segmented **`--hash-only` fast path**:

| Benchmark | Measured Median / Latency | Throughput / Details |
|---|---|---|
| Offline Parallel Audit — **Full-Request JSON + Diff + 8 Rules w/ busts** | **161.11 ms** (25.01 MiB, 3,256 turns, 1,628 findings) | **155.2 MiB/s** (linear 100 MiB est: 644.27 ms) |
| Offline Parallel Audit — **`--hash-only` + `item_hashes` w/ busts** | **51.02 ms** (25.00 MiB, 20,874 turns, 2,087 findings) | **490.0 MiB/s** (linear 100 MiB est: 204.08 ms) |
| Loopback Streaming SSE Proxy — **E2E Delta Overhead** (60 iters) | **p50 = 0.198 ms**, **p95 = 0.211 ms** | Direct p95 = 0.306 ms vs Proxy p95 = 0.517 ms |
| Loopback Streaming SSE Proxy — **Internal Processing Time** | **p50 = 0.060 ms**, **p95 = 0.088 ms** | Target `< 2.000 ms` p95 (PASS) |

### Controlled Before-vs-After MCP Agent Scenarios (10 Turns, `claude-sonnet-4-5`)

Measured live through `prefixscope proxy` against a wire-exact loopback mock Anthropic SSE server (~3,400-token 10-tool MCP + system prefix, list pricing $3.00 / $3.75 / $0.30 per MTok; monthly projection = per-session savings × 30,000 sessions/month):

| Scenario | Rule | Hit Rate (Before → After) | Findings (Before → After) | Input Cost / Session | Projected Savings (30k sessions/mo) |
|---|---|---|---|---|---|
| MCP Tool JSON Key Drift (`--stabilize` zero-code fix) | `PS002` | 0.0% → **99.2%** | `PS002×9` → `0` | $0.2226 → **$0.0391** | **$5,506.30/mo** |
| Volatile Clock in System Prompt (move to tail) | `PS001` | 0.0% → **99.2%** | `PS001×9` → `0` | $0.2212 → **$0.0389** | **$5,468.34/mo** |
| Historical `tool_result` Mutation (append-only) | `PS005` | 51.0% → **91.8%** | `PS005×8` → `0` | $0.2221 → **$0.0802** | **$4,256.87/mo** |

---

## How `prefixscope` Compares

| Capability | `prefixscope` (Rust + PyO3) | `kvdiff` (Node/TS) | `agenttrace` (Rust) | `agnix` (Rust) | `kanros` (Rust) |
|---|---|---|---|---|---|
| Primary focus | Wire-level KV-cache debugger, flamegraph & CI gate | Basic prompt cache diff proxy | Passive JSONL trace viewer & loop detector | Static linter for `AGENTS.md` / `SKILL.md` | Prompt evaluation runner |
| Provider KV block-boundary simulation (Anthropic / OpenAI / Gemini / vLLM) | Yes (4 providers) | Partial | No | No | No |
| Exact first-divergence byte + token + JSON path | Yes | Basic diff | No | N/A | N/A |
| Structured root-cause rule engine (`PS001`–`PS008`, `PS011`–`PS013`) | Yes | No | Loop rules only | Static lint rules | Eval assertions |
| Transparent SSE proxy + `--stabilize` + `--hash-only` | Yes (`<0.1 ms` proc p95) | Proxy only | No | No | No |
| Native Python `PyO3` + `pytest` regression fixture | Yes | No | No | No | No |
| Standalone zero-CDN HTML Flamegraph + SARIF 2.1.0 | Yes | No | TUI | SARIF | Report |

---

## Architecture (4 Contributor Extension Boundaries)

Each pluggable component is an isolated Rust trait in its own crate so external contributors can add a rule, provider, or trace adapter in 15–30 minutes:

```text
[Coding Agent / Python pytest / SDK]
   │  ANTHROPIC_BASE_URL=http://127.0.0.1:8787
   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ prefixscope-proxy (Tokio + Axum streaming HTTP/SSE)                  │
│   1. Loopback-only default + anti-SSRF redirect guard + path check   │
│   2. [Trait/Boundary 1] Stabilizer (--stabilize tool JSON key sort)  │
│   3. Secret header & payload scrubber + optional --hash-only mode    │
│   4. Bounded 256 KiB head+tail SSE tap (constant memory >2 MiB)      │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  or offline traces (.jsonl / .json)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ prefixscope-harnesses (Rayon parallel loader)                        │
│   [Trait/Boundary 2] TraceAdapter                                    │
│     • raw.rs (prefixscope-jsonl)  • claude_code.rs                   │
│     • codex.rs                    • opencode.rs                      │
└───────────────────────────────┬──────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ prefixscope-providers + prefixscope-core + prefixscope-rules         │
│   [Trait/Boundary 3] ProviderSpec                                    │
│     • anthropic.rs  • openai.rs  • gemini.rs  • vllm.rs              │
│   PrefixDiffEngine (preserve_order recursive JSON-path diff + cost)  │
│   [Trait/Boundary 4] CacheRule                                       │
│     • ps001_timestamp.rs ... ps008_destructive_compaction.rs         │
└───────────────────────────────┬──────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Outputs: prefixscope-report | prefixscope-cli | bindings/python PyO3 │
│   Terminal · JSON · SARIF 2.1.0 · Markdown PR · Zero-CDN HTML        │
└──────────────────────────────────────────────────────────────────────┘
```

### Install Prebuilt Binary or Python Wheel (`v0.1.0`)

Prebuilt binaries (`linux x86_64/aarch64`, `macos arm64/x86_64`, `windows x64`), native `PyO3` `abi3-py310` wheels, and `SHA256SUMS.txt` are published on [GitHub Releases](https://github.com/FaqihMSY/prefixscope/releases/latest):

```bash
# Linux x86_64 CLI (verify checksum before extracting)
curl -fsSLO https://github.com/FaqihMSY/prefixscope/releases/download/v0.1.0/prefixscope-x86_64-unknown-linux-gnu.tar.gz
curl -fsSLO https://github.com/FaqihMSY/prefixscope/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
tar -xzf prefixscope-x86_64-unknown-linux-gnu.tar.gz

# Python PyO3 wheel (Python 3.10+, replace wheel suffix for arm64/macOS/Windows)
pip install https://github.com/FaqihMSY/prefixscope/releases/download/v0.1.0/prefixscope-0.1.0-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
```

### Building from Source

```bash
# Rust CLI (default pure-Rust rustcrypto-tls; zero C/OpenSSL build deps)
cargo build --release -p prefixscope-cli

# Linux/macOS audited ring-backed TLS build for prefixscope-proxy
cargo test -p prefixscope-proxy --no-default-features --features ring-tls

# Python native PyO3 extension (Python 3.10+)
maturin develop --manifest-path bindings/python/Cargo.toml --release
pytest bindings/python/tests -v
```

---

## Contributing

We built `prefixscope` specifically so adding a new rule, provider, or trace adapter takes one file and one fixture test:

- Read [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Follow the copy-paste walkthrough in [`docs/add-a-rule-in-15-min.md`](docs/add-a-rule-in-15-min.md)
- Pick a starter ticket from [`good first issue`](https://github.com/FaqihMSY/prefixscope/issues?q=is%3Aopen+label%3A%22good+first+issue%22) or [`docs/GOOD_FIRST_ISSUES.md`](docs/GOOD_FIRST_ISSUES.md) (15 scoped issues across providers, adapters, and rules)

## License

Dual-licensed under either of [MIT License](LICENSE-MIT) or [Apache License, Version 2.0](LICENSE-APACHE), at your option.
