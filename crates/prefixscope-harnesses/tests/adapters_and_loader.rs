use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use chrono::{Duration, TimeZone, Utc};
use prefixscope_core::{
    CacheUsage, NormalizedTurn, PrefixSegment, RuleFinding, SegmentKind, Severity,
};
use prefixscope_harnesses::loader::analyze_turns_with_rules;
use prefixscope_harnesses::{
    AdapterRegistry, AuditOptions, ClaudeCodeAdapter, CodexAdapter, OpenCodeAdapter, RawRecordMeta,
    RawTraceAdapter, RawTraceRecord, TraceAdapter, analyze_turns, audit_paths,
    load_turns_from_file,
};
use prefixscope_rules::{CacheRule, RuleRegistry, TurnDiffContext};
use serde_json::json;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn test_tmp_dir(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("harnesses-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test tmp dir");
    dir
}

#[test]
fn registry_detects_all_four_adapters_accurately() {
    let reg = AdapterRegistry::default_registry();
    assert_eq!(
        reg.ids(),
        vec!["prefixscope-jsonl", "claude-code", "codex", "opencode"]
    );

    assert_eq!(
        reg.detect(r#"{"schema":"prefixscope-trace-v1","session_id":"s1","turn_index":0,"timestamp":"2026-12-30T00:00:00Z","provider":"anthropic"}"#)
            .map(TraceAdapter::id),
        Some("prefixscope-jsonl")
    );
    assert_eq!(
        reg.detect(
            r#"{"type":"user","sessionId":"cc-1","message":{"role":"user","content":"hi"}}"#
        )
        .map(TraceAdapter::id),
        Some("claude-code")
    );
    assert_eq!(
        reg.detect(r#"{"type":"session_meta","payload":{"id":"codex-1","model":"gpt-5-codex"}}"#)
            .map(TraceAdapter::id),
        Some("codex")
    );
    assert_eq!(
        reg.detect(r#"{"sessionID":"ses_1","role":"assistant","providerID":"anthropic","modelID":"claude-sonnet-4-5","parts":[]}"#)
            .map(TraceAdapter::id),
        Some("opencode")
    );
}

#[test]
fn raw_adapter_parses_golden_healthy_anthropic_with_high_hit_rate_and_zero_findings() {
    let path = fixture_path("healthy_anthropic.jsonl");
    let batch = audit_paths(&[path], &AuditOptions::default()).expect("audit healthy");
    assert_eq!(batch.warnings.len(), 0);
    assert_eq!(batch.sessions.len(), 1);

    let report = &batch.sessions[0];
    assert_eq!(report.provider, "anthropic");
    assert_eq!(report.model, "claude-sonnet-4-5");
    assert_eq!(report.total_turns, 12);
    assert!(
        report.overall_expected_hit_rate >= 0.90,
        "expected hit rate >= 0.90, got {}",
        report.overall_expected_hit_rate
    );
    let actual = report.overall_actual_hit_rate.expect("actual hit rate");
    assert!(actual >= 0.90, "actual hit rate >= 0.90, got {actual}");
    assert!(
        report.findings_by_code.is_empty(),
        "expected 0 findings on healthy session, got {:?}",
        report.findings_by_code
    );
}

#[test]
fn raw_adapter_parses_busted_mcp_session_and_detects_ps001_ps002_ps005() {
    let path = fixture_path("busted_mcp_session.jsonl");
    let batch = audit_paths(&[path], &AuditOptions::default()).expect("audit busted");
    assert_eq!(batch.warnings.len(), 0);
    assert_eq!(batch.sessions.len(), 1);

    let report = &batch.sessions[0];
    assert_eq!(report.total_turns, 6);
    assert!(
        report.findings_by_code.contains_key("PS001"),
        "expected PS001 in {:?}",
        report.findings_by_code
    );
    assert!(
        report.findings_by_code.contains_key("PS002"),
        "expected PS002 in {:?}",
        report.findings_by_code
    );
    assert!(
        report.findings_by_code.contains_key("PS005"),
        "expected PS005 in {:?}",
        report.findings_by_code
    );
    assert!(
        report.total_wasted_usd > 0.01,
        "expected realistic wasted USD > 0.01, got {}",
        report.total_wasted_usd
    );
    assert!(report.total_busted_tokens > 3000);
}

#[test]
fn claude_code_adapter_parses_golden_sample_and_skips_progress_and_summary() {
    let path = fixture_path("claude_code_sample.jsonl");
    let batch = audit_paths(&[path], &AuditOptions::default()).expect("audit claude code");
    assert_eq!(batch.warnings.len(), 0);
    assert_eq!(batch.files[0].adapter_id.as_deref(), Some("claude-code"));
    assert_eq!(batch.sessions.len(), 1);

    let report = &batch.sessions[0];
    assert_eq!(report.session_id, "cc-demo-8a91");
    assert_eq!(report.provider, "anthropic");
    assert_eq!(report.total_turns, 3);
    assert!(
        report.findings_by_code.is_empty(),
        "healthy Claude Code passive log must produce 0 findings, got {:?}",
        report.findings_by_code
    );
    let actual = report.overall_actual_hit_rate.expect("usage present");
    assert!(
        actual >= 0.80,
        "expected repeat-turn actual hit rate >= 0.80, got {actual}"
    );
    assert!(
        report.overall_expected_hit_rate >= 0.80,
        "expected repeat-turn expected hit rate >= 0.80, got {}",
        report.overall_expected_hit_rate
    );
    assert_eq!(
        report.turns[1].usage.expect("t1 usage").cache_read_tokens,
        14610
    );
    assert_eq!(
        report.turns[0].usage.expect("t0 usage").cache_write_tokens,
        14200
    );
}

#[test]
fn claude_code_adapter_handles_malformed_lines_and_deduplicates_streaming_msg_ids() {
    let adapter = ClaudeCodeAdapter;
    let lines = vec![
        r#"{"type":"progress","sessionId":"cc-err","data":{"step":1}}"#,
        r#"{ broken json line"#,
        r#"{"type":"user","sessionId":"cc-err","timestamp":"2026-12-30T10:00:00Z","message":{"role":"user","content":"Hello"}}"#,
        r#"{"type":"assistant","sessionId":"cc-err","timestamp":"2026-12-30T10:00:05Z","message":{"id":"msg_dup","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"thinking","thinking":"..."}],"usage":{"input_tokens":100,"cache_creation_input_tokens":1200,"cache_read_input_tokens":0,"output_tokens":10}}}"#,
        r#"{"type":"assistant","sessionId":"cc-err","timestamp":"2026-12-30T10:00:06Z","message":{"id":"msg_dup","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"text","text":"Hi!"}],"usage":{"input_tokens":100,"cache_creation_input_tokens":1200,"cache_read_input_tokens":0,"output_tokens":45}}}"#,
        r#"{"type":"summary","summary":"done"}"#,
    ];

    let (turns, warnings) = adapter.parse_lines(&lines);
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].line, 2);
    assert_eq!(
        turns.len(),
        1,
        "duplicate message.id chunks must collapse into 1 turn"
    );
    assert_eq!(turns[0].usage.expect("usage").output_tokens, 45);
}

#[test]
fn codex_adapter_parses_golden_sample_with_token_count_usage() {
    let path = fixture_path("codex_sample.jsonl");
    let batch = audit_paths(&[path], &AuditOptions::default()).expect("audit codex");
    assert_eq!(batch.warnings.len(), 0);
    assert_eq!(batch.files[0].adapter_id.as_deref(), Some("codex"));
    assert_eq!(batch.sessions.len(), 1);

    let report = &batch.sessions[0];
    assert_eq!(report.session_id, "codex-rollout-42");
    assert_eq!(report.provider, "openai");
    assert_eq!(report.model, "gpt-5-codex");
    assert_eq!(report.total_turns, 3);
    assert!(
        report.findings_by_code.is_empty(),
        "healthy Codex fixture must produce 0 findings, got {:?}",
        report.findings_by_code
    );
    assert_eq!(report.turns[1].usage.expect("t1").cache_read_tokens, 2176);
    assert_eq!(report.turns[2].usage.expect("t2").cache_read_tokens, 2304);
    assert!(report.overall_expected_hit_rate >= 0.80);
    assert!(report.overall_actual_hit_rate.expect("actual") >= 0.80);
}

#[test]
fn codex_adapter_parses_exec_json_format_and_survives_malformed_lines() {
    let adapter = CodexAdapter;
    let lines = vec![
        r#"{"type":"thread.started","thread_id":"thr_01","model":"gpt-5-codex"}"#,
        r#"not valid json!!!"#,
        r#"{"type":"item.completed","item":{"role":"user","content":"Run tests"}}"#,
        r#"{"type":"turn.completed","timestamp":"2026-12-30T11:00:00Z","usage":{"input_tokens":2048,"cached_input_tokens":1536,"output_tokens":90}}"#,
    ];

    let (turns, warnings) = adapter.parse_lines(&lines);
    assert_eq!(warnings.len(), 1);
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].session_id, "thr_01");
    let u = turns[0].usage.expect("usage");
    assert_eq!(u.total_input_tokens, 2048);
    assert_eq!(u.cache_read_tokens, 1536);
}

#[test]
fn opencode_adapter_parses_both_export_document_and_jsonl() {
    let export_json = json!({
        "info": {"id": "ses_oc_01", "title": "Fix cache bug"},
        "messages": [
            {
                "info": {"id": "m1", "sessionID": "ses_oc_01", "role": "user", "time": {"created": 1767090000000_i64}},
                "parts": [{"type": "text", "text": "Inspect cache alignment"}]
            },
            {
                "info": {
                    "id": "m2",
                    "sessionID": "ses_oc_01",
                    "role": "assistant",
                    "providerID": "anthropic",
                    "modelID": "claude-sonnet-4-5",
                    "time": {"created": 1767090010000_i64},
                    "tokens": {"input": 200, "output": 80, "cache": {"read": 0, "write": 2200}}
                },
                "parts": [{"type": "text", "text": "Looking into alignment."}]
            },
            {
                "info": {"id": "m3", "sessionID": "ses_oc_01", "role": "user", "time": {"created": 1767090020000_i64}},
                "parts": [{"type": "text", "text": "And check OpenAI blocks too."}]
            },
            {
                "info": {
                    "id": "m4",
                    "sessionID": "ses_oc_01",
                    "role": "assistant",
                    "providerID": "anthropic",
                    "modelID": "claude-sonnet-4-5",
                    "time": {"created": 1767090030000_i64},
                    "tokens": {"input": 90, "output": 70, "cache": {"read": 2400, "write": 110}}
                },
                "parts": [{"type": "text", "text": "OpenAI uses 1024 + 128 step."}]
            }
        ]
    });

    let dir = test_tmp_dir("opencode");
    let export_file = dir.join("session.json");
    fs::write(
        &export_file,
        serde_json::to_string_pretty(&export_json).expect("pretty json"),
    )
    .expect("write export");

    let reg = AdapterRegistry::default_registry();
    let loaded = load_turns_from_file(&export_file, &reg).expect("load opencode export");
    assert_eq!(loaded.adapter_id.as_deref(), Some("opencode"));
    assert!(loaded.warnings.is_empty());
    assert_eq!(loaded.turns.len(), 2);
    assert_eq!(loaded.turns[1].usage.expect("u1").cache_read_tokens, 2400);

    // Also test JSONL line form directly.
    let oc = OpenCodeAdapter;
    let jsonl_lines = vec![
        r#"{"sessionID":"ses_jsonl","role":"user","parts":[{"type":"text","text":"hi"}]}"#,
        r#"{"sessionID":"ses_jsonl","role":"assistant","providerID":"google","modelID":"gemini-2.5-pro","tokens":{"input":100,"output":40,"cache":{"read":1800,"write":0}},"parts":[{"type":"text","text":"hello"}]}"#,
    ];
    let (j_turns, j_warns) = oc.parse_lines(&jsonl_lines);
    assert!(j_warns.is_empty());
    assert_eq!(j_turns.len(), 1);
    assert_eq!(j_turns[0].provider, "gemini");
    assert_eq!(j_turns[0].usage.expect("u").cache_read_tokens, 1800);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn raw_adapter_hash_only_record_preserves_hashes_without_prompt_text() {
    let seg = PrefixSegment::from_value(
        SegmentKind::System,
        "$.system",
        json!("TOP_SECRET_PROMPT_STRING"),
    );
    let turn = NormalizedTurn {
        turn_index: 0,
        session_id: "hash-sess".to_string(),
        provider: "openai".to_string(),
        model: "gpt-4o".to_string(),
        timestamp: Utc::now(),
        segments: vec![seg.clone()],
        cache_breakpoints: Vec::new(),
        ttl_seconds: Some(300),
        usage: Some(CacheUsage {
            total_input_tokens: 1500,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 20,
        }),
        raw_request: Some(json!({"system": "TOP_SECRET_PROMPT_STRING"})),
        partial_prefix: false,
        source_file: None,
        source_line: None,
    };

    let rec = RawTraceRecord::from_turn(
        &turn,
        RawRecordMeta {
            path: Some("/v1/chat/completions".to_string()),
            hash_only: true,
            proxy_overhead_us: Some(120),
            ..RawRecordMeta::default()
        },
    );
    let serialized = serde_json::to_string(&rec).expect("serialize");
    assert!(!serialized.contains("TOP_SECRET_PROMPT_STRING"));

    let parsed = RawTraceAdapter
        .parse_line(&serialized)
        .expect("parse hash-only")
        .expect("some turn");
    assert!(parsed.raw_request.is_none());
    assert_eq!(parsed.segments[0].sha256, seg.sha256);
    assert_eq!(parsed.segments[0].token_count, seg.token_count);
    assert!(parsed.segments[0].canonical_bytes.is_empty());
}

#[test]
fn audit_paths_parallel_recursive_directory_handles_malformed_lines_safely() {
    let dir = test_tmp_dir("recursive");
    let nested = dir.join("sub_a").join("sub_b");
    fs::create_dir_all(&nested).expect("mkdir nested");

    // Copy healthy fixture + a corrupted claude code trace + an unrelated .txt file (ignored).
    fs::copy(
        fixture_path("claude_code_sample.jsonl"),
        dir.join("cc_ok.jsonl"),
    )
    .expect("copy cc");
    fs::copy(
        fixture_path("codex_sample.jsonl"),
        nested.join("codex_ok.jsonl"),
    )
    .expect("copy codex");
    fs::write(
        nested.join("corrupted.jsonl"),
        concat!(
            "{\"type\":\"user\",\"sessionId\":\"bad-1\",\"message\":{\"role\":\"user\",\"content\":\"hi\"}}\n",
            "<<< MALFORMED LINE 2 >>>\n",
            "{\"type\":\"assistant\",\"sessionId\":\"bad-1\",\"timestamp\":\"2026-12-30T10:00:00Z\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-5\",\"content\":\"ok\",\"usage\":{\"input_tokens\":50,\"cache_read_input_tokens\":1000,\"cache_creation_input_tokens\":0,\"output_tokens\":20}}}\n",
            "{broken\n"
        ),
    )
    .expect("write corrupted");
    fs::write(dir.join("notes.txt"), "not a jsonl trace").expect("write txt");

    let batch =
        audit_paths(std::slice::from_ref(&dir), &AuditOptions::default()).expect("recursive audit");
    assert_eq!(
        batch.total_files, 3,
        "should ignore notes.txt and audit 3 jsonl files"
    );
    assert_eq!(batch.sessions.len(), 3);
    assert_eq!(
        batch.warnings.len(),
        2,
        "must report 2 malformed lines safely"
    );

    let combined = batch.combined_report().expect("combined report");
    assert_eq!(combined.total_turns, 3 + 3 + 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn audit_paths_provider_override_switches_block_alignment() {
    let path = fixture_path("codex_sample.jsonl");
    let batch = audit_paths(
        &[path],
        &AuditOptions {
            provider_override: Some("vllm".to_string()),
            kv_block_size: None,
        },
    )
    .expect("audit with override");
    assert_eq!(batch.sessions[0].provider, "vllm");
}

// ============================================================================
// Compound Hardening Regression Tests (H2, H12, M3, M4, L1, L2, L3)
// ============================================================================

#[test]
fn regression_h2_first_line_over_64kib_detected_and_parsed() {
    let dir = test_tmp_dir("h2-bigline");
    let file = dir.join("big_first_line.jsonl");

    // First line > 80 KiB (previously truncated at 64 KiB and failed detection).
    let huge_system = "Long instruction paragraph for prompt caching. ".repeat(1800);
    assert!(huge_system.len() > 75_000);
    let rec0 = json!({
        "schema": "prefixscope-trace-v1",
        "session_id": "big-1",
        "turn_index": 0,
        "timestamp": "2026-12-30T10:00:00Z",
        "provider": "openai",
        "model": "gpt-4o",
        "request": {
            "model": "gpt-4o",
            "messages": [{"role": "system", "content": huge_system}, {"role": "user", "content": "hi"}]
        }
    });
    fs::write(&file, format!("{}\n", rec0)).expect("write big line");

    let batch = audit_paths(&[file], &AuditOptions::default()).expect("audit big line");
    assert_eq!(batch.warnings.len(), 0);
    assert_eq!(
        batch.files[0].adapter_id.as_deref(),
        Some("prefixscope-jsonl")
    );
    assert_eq!(batch.sessions.len(), 1);
    assert_eq!(batch.sessions[0].total_turns, 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn regression_h12_cross_file_session_merging_and_positional_repeat_rate() {
    let dir = test_tmp_dir("h12-merge");
    let p1 = dir.join("part1.jsonl");
    let p2 = dir.join("part2.jsonl");
    let sys = "stable cross file prompt text ".repeat(300);

    let line = |sid: &str, idx: usize, sec: u32, msgs: serde_json::Value, cached: u64| {
        let mut all_msgs = vec![json!({"role": "system", "content": sys})];
        all_msgs.extend(msgs.as_array().unwrap().iter().cloned());
        json!({
            "schema": "prefixscope-trace-v1",
            "session_id": sid,
            "turn_index": idx,
            "timestamp": format!("2026-12-30T10:00:{sec:02}Z"),
            "provider": "openai",
            "model": "gpt-4o",
            "request": {"model": "gpt-4o", "messages": all_msgs},
            "usage": {"total_input_tokens": 2000, "cache_read_tokens": cached, "cache_write_tokens": 0, "output_tokens": 20}
        })
        .to_string()
    };

    // Split "split-sess" across p1 (turns 0, 1) and p2 (turns 2, 3), plus a second session starting at turn_index 5.
    fs::write(
        &p1,
        format!(
            "{}\n{}\n",
            line(
                "split-sess",
                0,
                1,
                json!([{"role": "user", "content": "a"}]),
                0
            ),
            line(
                "split-sess",
                1,
                10,
                json!([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]),
                1800
            )
        ),
    )
    .expect("write p1");
    fs::write(
        &p2,
        format!(
            "{}\n{}\n{}\n{}\n",
            line("split-sess", 2, 20, json!([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]), 1850),
            line("split-sess", 3, 30, json!([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]), 1900),
            line("offset-sess", 5, 1, json!([{"role": "user", "content": "x"}]), 0),
            line("offset-sess", 6, 10, json!([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]), 1900)
        ),
    )
    .expect("write p2");

    let batch = audit_paths(&[p1, p2], &AuditOptions::default()).expect("cross-file audit");
    assert_eq!(
        batch.sessions.len(),
        2,
        "split-sess must merge across files"
    );
    let merged = batch
        .sessions
        .iter()
        .find(|s| s.session_id == "split-sess")
        .expect("merged split-sess");
    assert_eq!(merged.total_turns, 4);
    assert!(merged.overall_expected_hit_rate >= 0.85);

    // Combined report must exclude offset-sess's cold-start first turn (turn_index == 5, pos == 0)!
    let combined = batch.combined_report().expect("combined");
    let actual = combined.overall_actual_hit_rate.expect("actual");
    let expected_actual = (1800.0 + 1850.0 + 1900.0 + 1900.0) / (4.0 * 2000.0);
    assert!(
        (actual - expected_actual).abs() < 1e-6,
        "combined actual hit rate must exclude cold start at pos==0 even when turn_index>0: got {actual}, want {expected_actual}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn regression_m3_utf8_bom_all_four_adapters() {
    let dir = test_tmp_dir("m3-bom");
    let reg = AdapterRegistry::default_registry();

    let cases: [(&str, &str, &str); 4] = [
        (
            "raw.jsonl",
            "prefixscope-jsonl",
            "\u{FEFF}{\"schema\":\"prefixscope-trace-v1\",\"session_id\":\"s1\",\"turn_index\":0,\"timestamp\":\"2026-12-30T00:00:00Z\",\"provider\":\"openai\",\"model\":\"gpt-4o\",\"request\":{\"model\":\"gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}}\n",
        ),
        (
            "cc.jsonl",
            "claude-code",
            "\u{FEFF}{\"type\":\"user\",\"sessionId\":\"cc-bom\",\"timestamp\":\"2026-12-30T00:00:00Z\",\"message\":{\"role\":\"user\",\"content\":\"hi\"}}\n{\"type\":\"assistant\",\"sessionId\":\"cc-bom\",\"timestamp\":\"2026-12-30T00:00:05Z\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-5\",\"content\":\"ok\",\"usage\":{\"input_tokens\":50,\"cache_read_input_tokens\":1200,\"cache_creation_input_tokens\":0,\"output_tokens\":10}}}\n",
        ),
        (
            "codex.jsonl",
            "codex",
            "\u{FEFF}{\"type\":\"thread.started\",\"thread_id\":\"cx-bom\",\"model\":\"gpt-5-codex\"}\n{\"type\":\"turn.completed\",\"timestamp\":\"2026-12-30T00:00:05Z\",\"usage\":{\"input_tokens\":1500,\"cached_input_tokens\":1024,\"output_tokens\":20}}\n",
        ),
        (
            "opencode.json",
            "opencode",
            "\u{FEFF}{\"info\":{\"id\":\"oc-bom\"},\"messages\":[{\"info\":{\"sessionID\":\"oc-bom\",\"role\":\"assistant\",\"providerID\":\"anthropic\",\"modelID\":\"claude-sonnet-4-5\",\"tokens\":{\"input\":50,\"output\":20,\"cache\":{\"read\":1200,\"write\":0}}},\"parts\":[{\"type\":\"text\",\"text\":\"ok\"}]}]}",
        ),
    ];

    for (fname, expected_adapter, content) in cases {
        let f = dir.join(fname);
        fs::write(&f, content.as_bytes()).expect("write bom");
        let loaded = load_turns_from_file(&f, &reg).expect("load bom");
        assert_eq!(
            loaded.adapter_id.as_deref(),
            Some(expected_adapter),
            "BOM file {fname} failed detection"
        );
        assert!(
            loaded.warnings.is_empty(),
            "BOM file {fname} had warnings: {:?}",
            loaded.warnings
        );
        assert_eq!(
            loaded.turns.len(),
            1,
            "BOM file {fname} should parse 1 turn"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn regression_m4_claude_code_sidechain_isolation_and_summary_compaction() {
    let adapter = ClaudeCodeAdapter;
    let lines = vec![
        r#"{"type":"user","sessionId":"cc-m4","isSidechain":false,"timestamp":"2026-12-30T10:00:00Z","message":{"role":"user","content":"Main turn 0"}}"#,
        r#"{"type":"assistant","sessionId":"cc-m4","isSidechain":false,"timestamp":"2026-12-30T10:00:05Z","message":{"id":"a0","role":"assistant","model":"claude-sonnet-4-5","content":"Main reply 0","usage":{"input_tokens":100,"cache_creation_input_tokens":5000,"cache_read_input_tokens":0,"output_tokens":40}}}"#,
        // Sidechain subagent turn must NOT pollute main session history!
        r#"{"type":"user","sessionId":"cc-m4","isSidechain":true,"timestamp":"2026-12-30T10:00:08Z","message":{"role":"user","content":"Subagent task"}}"#,
        r#"{"type":"assistant","sessionId":"cc-m4","isSidechain":true,"timestamp":"2026-12-30T10:00:09Z","message":{"id":"s0","role":"assistant","model":"claude-sonnet-4-5","content":"Subagent result","usage":{"input_tokens":50,"cache_creation_input_tokens":2000,"cache_read_input_tokens":0,"output_tokens":20}}}"#,
        r#"{"type":"user","sessionId":"cc-m4","isSidechain":false,"timestamp":"2026-12-30T10:00:12Z","message":{"role":"user","content":"Main turn 1"}}"#,
        r#"{"type":"assistant","sessionId":"cc-m4","isSidechain":false,"timestamp":"2026-12-30T10:00:15Z","message":{"id":"a1","role":"assistant","model":"claude-sonnet-4-5","content":"Main reply 1","usage":{"input_tokens":80,"cache_creation_input_tokens":100,"cache_read_input_tokens":5100,"output_tokens":30}}}"#,
        // Mid-session compaction summary followed by a new turn -> triggers PS008!
        r#"{"type":"summary","sessionId":"cc-m4","isSidechain":false,"summary":"Compacted earlier context"}"#,
        r#"{"type":"user","sessionId":"cc-m4","isSidechain":false,"timestamp":"2026-12-30T10:00:25Z","message":{"role":"user","content":"Main turn 2 after compaction"}}"#,
        r#"{"type":"assistant","sessionId":"cc-m4","isSidechain":false,"timestamp":"2026-12-30T10:00:30Z","message":{"id":"a2","role":"assistant","model":"claude-sonnet-4-5","content":"Main reply 2","usage":{"input_tokens":100,"cache_creation_input_tokens":2000,"cache_read_input_tokens":0,"output_tokens":30}}}"#,
    ];

    let (turns, warnings) = adapter.parse_lines(&lines);
    assert!(warnings.is_empty());
    let sessions = prefixscope_harnesses::analyze_turns(turns, None);
    assert_eq!(
        sessions.len(),
        2,
        "main and sidechain must be isolated into 2 sessions"
    );

    let main_sess = sessions
        .iter()
        .find(|s| s.session_id == "cc-m4")
        .expect("main");
    let side_sess = sessions
        .iter()
        .find(|s| s.session_id == "cc-m4:sidechain")
        .expect("sidechain");
    assert_eq!(main_sess.total_turns, 3);
    assert_eq!(side_sess.total_turns, 1);
    assert!(
        main_sess.turns[1].findings.is_empty(),
        "turn 1 must remain clean despite interleaved sidechain"
    );
    assert!(
        main_sess.turns[2]
            .findings
            .iter()
            .any(|f| f.rule_code == "PS008"),
        "mid-session summary compaction must trigger PS008 on turn 2: {:?}",
        main_sess.turns[2].findings
    );
}

#[test]
fn regression_l1_parallel_raw_blank_line_numbers_exact() {
    // Build > 64 KiB buffer with intentional blank lines before a malformed line.
    let valid_line = r#"{"schema":"prefixscope-trace-v1","session_id":"s-l1","turn_index":0,"timestamp":"2026-12-30T00:00:00Z","provider":"openai","model":"gpt-4o","segments":[{"kind":"system","json_path":"$.system","token_count":100,"sha256":"abc123"}]}"#;
    let mut buf = String::new();
    let mut line_no = 0usize;
    while buf.len() < 70 * 1024 {
        buf.push_str(valid_line);
        buf.push('\n');
        line_no += 1;
    }
    // Insert 2 blank lines, then 1 malformed line.
    buf.push('\n');
    line_no += 1;
    buf.push('\n');
    line_no += 1;
    buf.push_str("{broken json}\n");
    let expected_bad_line = line_no + 1;

    let (_turns, warnings, _total) = RawTraceAdapter::parse_bytes_parallel(buf.as_bytes());
    assert_eq!(warnings.len(), 1);
    assert_eq!(
        warnings[0].line, expected_bad_line,
        "parallel parser must report exact physical line number including preceding blank lines"
    );
}

#[test]
fn regression_l2_and_l3_source_locations_and_kv_block_size_option() {
    let dir = test_tmp_dir("l2-l3");
    let f = dir.join("vllm_blocks.jsonl");
    // ~90 tokens prompt: survives 80 tokens under block_size=16, 64 tokens under block_size=64.
    let sys = "local vllm kv block page alignment test prompt word ".repeat(10);
    let rec0 = json!({
        "schema": "prefixscope-trace-v1",
        "session_id": "vllm-kv",
        "turn_index": 0,
        "timestamp": "2026-12-30T10:00:00Z",
        "provider": "vllm",
        "model": "Qwen/Qwen3-32B",
        "request": {"model": "Qwen/Qwen3-32B", "messages": [{"role": "system", "content": sys}, {"role": "user", "content": "q0"}]}
    });
    let rec1 = json!({
        "schema": "prefixscope-trace-v1",
        "session_id": "vllm-kv",
        "turn_index": 1,
        "timestamp": "2026-12-30T10:00:10Z",
        "provider": "vllm",
        "model": "Qwen/Qwen3-32B",
        "request": {"model": "Qwen/Qwen3-32B", "messages": [{"role": "system", "content": sys}, {"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}]}
    });
    fs::write(&f, format!("{rec0}\n\n{rec1}\n")).expect("write vllm");

    let b16 = audit_paths(
        std::slice::from_ref(&f),
        &AuditOptions {
            provider_override: None,
            kv_block_size: Some(16),
        },
    )
    .expect("audit 16");
    let b64 = audit_paths(
        std::slice::from_ref(&f),
        &AuditOptions {
            provider_override: None,
            kv_block_size: Some(64),
        },
    )
    .expect("audit 64");

    assert_eq!(b16.sessions[0].turns[0].source_line, Some(1));
    assert_eq!(b16.sessions[0].turns[1].source_line, Some(3));
    assert!(
        b16.sessions[0].turns[1]
            .source_file
            .as_deref()
            .unwrap()
            .ends_with("vllm_blocks.jsonl")
    );
    assert_eq!(b16.sessions[0].turns[1].survived_cached_tokens % 16, 0);
    assert_eq!(b64.sessions[0].turns[1].survived_cached_tokens % 64, 0);
    assert!(
        b16.sessions[0].turns[1].survived_cached_tokens
            > b64.sessions[0].turns[1].survived_cached_tokens
    );

    let _ = fs::remove_dir_all(&dir);
}

struct IntactPrefixProbeRule {
    invocations: Arc<AtomicUsize>,
}

impl CacheRule for IntactPrefixProbeRule {
    fn code(&self) -> &'static str {
        "PS999"
    }

    fn name(&self) -> &'static str {
        "intact-prefix-probe"
    }

    fn severity(&self) -> Severity {
        Severity::Warning
    }

    fn description(&self) -> &'static str {
        "Test probe verifying rules evaluate unconditionally even when prefix is intact"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        self.invocations.fetch_add(1, Ordering::SeqCst);
        let prev = ctx.prev_turn?;
        if ctx.diff.divergence.is_none()
            && !ctx.diff.ttl_expired
            && ctx.curr_turn.cache_breakpoints.is_empty()
            && prev.model != ctx.curr_turn.model
        {
            return Some(RuleFinding {
                rule_code: self.code().to_string(),
                rule_name: self.name().to_string(),
                severity: self.severity(),
                json_path: "$.model".to_string(),
                explanation: format!(
                    "Model switched from `{}` to `{}` with intact prefix",
                    prev.model, ctx.curr_turn.model
                ),
                remediation: "Keep the model constant across turns.".to_string(),
                estimated_wasted_tokens: ctx.diff.prev_total_tokens,
            });
        }
        None
    }
}

#[test]
fn regression_offline_loader_evaluates_rules_unconditionally_on_intact_prefix_turns() {
    let t0_ts = Utc.timestamp_opt(1_767_200_000, 0).single().unwrap();
    let sys_text = "Stable system prompt instructions for caching. ".repeat(150);
    let sys_seg = PrefixSegment::from_value(SegmentKind::System, "$.system", json!(sys_text));
    let msg0 = PrefixSegment::from_value(
        SegmentKind::Messages,
        "$.messages",
        json!([{"role": "user", "content": "Hello"}]),
    );
    let msg1 = PrefixSegment::from_value(
        SegmentKind::Messages,
        "$.messages",
        json!([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Next question"}
        ]),
    );

    let turn0 = NormalizedTurn {
        turn_index: 0,
        session_id: "intact-probe-sess".to_string(),
        provider: "openai".to_string(),
        model: "gpt-4o".to_string(),
        timestamp: t0_ts,
        segments: vec![sys_seg.clone(), msg0],
        cache_breakpoints: Vec::new(),
        ttl_seconds: Some(300),
        usage: None,
        raw_request: None,
        partial_prefix: false,
        source_file: None,
        source_line: None,
    };
    let turn1 = NormalizedTurn {
        turn_index: 1,
        session_id: "intact-probe-sess".to_string(),
        provider: "openai".to_string(),
        model: "gpt-4o-mini".to_string(),
        timestamp: t0_ts + Duration::seconds(10),
        segments: vec![sys_seg, msg1],
        cache_breakpoints: Vec::new(),
        ttl_seconds: Some(300),
        usage: None,
        raw_request: None,
        partial_prefix: false,
        source_file: None,
        source_line: None,
    };

    // 1. Custom intact-prefix rule must be evaluated on EVERY turn (both turn 0 and intact turn 1)
    //    even though divergence is None, ttl_expired is false, and cache_breakpoints is empty.
    let invocations = Arc::new(AtomicUsize::new(0));
    let mut custom_rules = RuleRegistry::default_registry();
    custom_rules.register(Box::new(IntactPrefixProbeRule {
        invocations: Arc::clone(&invocations),
    }));
    let custom_sessions = analyze_turns_with_rules(
        vec![turn0.clone(), turn1.clone()],
        &AuditOptions::default(),
        &custom_rules,
    );
    assert_eq!(
        invocations.load(Ordering::SeqCst),
        2,
        "RuleRegistry must run on both cold-start turn 0 and intact-prefix turn 1"
    );
    assert_eq!(custom_sessions.len(), 1);
    assert!(custom_sessions[0].turns[1].divergence.is_none());
    assert!(!custom_sessions[0].turns[1].ttl_expired);
    assert!(
        custom_sessions[0].turns[1]
            .findings
            .iter()
            .any(|f| f.rule_code == "PS999"),
        "intact-prefix rule must fire in offline loader; got {:?}",
        custom_sessions[0].turns[1].findings
    );

    // 2. Default built-in rules must fire PS011 on the intact-prefix model switch,
    //    and emit 0 false positives on an intact same-model turn pair.
    let switch_sessions = analyze_turns(vec![turn0.clone(), turn1.clone()], None);
    assert_eq!(switch_sessions.len(), 1);
    assert_eq!(
        switch_sessions[0].findings_by_code.get("PS011"),
        Some(&1),
        "PS011 must fire on intact-prefix model switch in offline loader: {:?}",
        switch_sessions[0].findings_by_code
    );
    assert_eq!(switch_sessions[0].findings_by_code.len(), 1);

    let mut same_model_turn1 = turn1;
    same_model_turn1.model = "gpt-4o".to_string();
    let default_sessions = analyze_turns(vec![turn0, same_model_turn1], None);
    assert_eq!(default_sessions.len(), 1);
    assert!(
        default_sessions[0].findings_by_code.is_empty(),
        "default built-in rules must not emit false positives on intact same-model turns: {:?}",
        default_sessions[0].findings_by_code
    );
}

#[test]
fn production_audit_paths_detects_ps012_and_ps013_with_exact_values() {
    let tmp = test_tmp_dir("ps012-ps013-prod");
    let trace_file = tmp.join("ps012_ps013.jsonl");
    let base_ts = Utc.with_ymd_and_hms(2026, 12, 31, 10, 0, 0).unwrap();
    let stable_sys = "You are a deterministic assistant with large stable context. ".repeat(90);

    let raw_key_0 = "opaque-routing-salt-aaa";
    let raw_key_1 = "opaque-routing-salt-bbb";

    let records = [
        json!({
            "schema": "prefixscope-trace-v1",
            "session_id": "sess-ps012",
            "turn_index": 0,
            "timestamp": base_ts,
            "provider": "anthropic",
            "model": "claude-sonnet-4-5",
            "path": "/v1/messages",
            "request": {
                "model": "claude-sonnet-4-5",
                "system": format!("{stable_sys}\n- mcp://550e8400-e29b-41d4-a716-446655440000\n- mcp://6ba7b810-9dad-11d1-80b4-00c04fd430c8"),
                "messages": [{"role": "user", "content": "turn 0"}]
            }
        }),
        json!({
            "schema": "prefixscope-trace-v1",
            "session_id": "sess-ps012",
            "turn_index": 1,
            "timestamp": base_ts + Duration::seconds(5),
            "provider": "anthropic",
            "model": "claude-sonnet-4-5",
            "path": "/v1/messages",
            "request": {
                "model": "claude-sonnet-4-5",
                "system": format!("{stable_sys}\n- mcp://6ba7b810-9dad-11d1-80b4-00c04fd430c8\n- mcp://550e8400-e29b-41d4-a716-446655440000"),
                "messages": [
                    {"role": "user", "content": "turn 0"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "turn 1"}
                ]
            }
        }),
        json!({
            "schema": "prefixscope-trace-v1",
            "session_id": "sess-ps013",
            "turn_index": 0,
            "timestamp": base_ts,
            "provider": "openai",
            "model": "gpt-4o",
            "path": "/v1/chat/completions",
            "request": {
                "model": "gpt-4o",
                "prompt_cache_key": raw_key_0,
                "messages": [
                    {"role": "system", "content": stable_sys},
                    {"role": "user", "content": "turn 0"}
                ]
            }
        }),
        json!({
            "schema": "prefixscope-trace-v1",
            "session_id": "sess-ps013",
            "turn_index": 1,
            "timestamp": base_ts + Duration::seconds(5),
            "provider": "openai",
            "model": "gpt-4o",
            "path": "/v1/chat/completions",
            "request": {
                "model": "gpt-4o",
                "prompt_cache_key": raw_key_1,
                "messages": [
                    {"role": "system", "content": stable_sys},
                    {"role": "user", "content": "turn 0"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "turn 1"}
                ]
            }
        }),
    ];

    let payload = records
        .iter()
        .map(|rec| serde_json::to_string(rec).expect("serialize"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&trace_file, payload).expect("write jsonl");

    let batch =
        audit_paths(std::slice::from_ref(&trace_file), &AuditOptions::default()).expect("audit");
    let s12 = batch
        .sessions
        .iter()
        .find(|s| s.session_id == "sess-ps012")
        .expect("sess-ps012");
    let f12 = s12.turns[1]
        .findings
        .iter()
        .find(|f| f.rule_code == "PS012")
        .expect("PS012 must fire through audit_paths");
    assert_eq!(f12.json_path, "$.system");
    assert!(f12.estimated_wasted_tokens > 0);
    assert!(
        s12.turns[1]
            .findings
            .iter()
            .all(|f| f.rule_code != "PS001" && f.rule_code != "PS004"),
        "must not double-fire PS001/PS004 alongside PS012: {:?}",
        s12.turns[1].findings
    );

    let s13 = batch
        .sessions
        .iter()
        .find(|s| s.session_id == "sess-ps013")
        .expect("sess-ps013");
    let f13 = s13.turns[1]
        .findings
        .iter()
        .find(|f| f.rule_code == "PS013")
        .expect("PS013 must fire through audit_paths");
    assert_eq!(f13.json_path, "$.prompt_cache_key");
    assert!(f13.estimated_wasted_tokens > 0);
    assert!(!f13.explanation.contains(raw_key_0));
    assert!(!f13.explanation.contains(raw_key_1));

    let _ = fs::remove_dir_all(&tmp);
}
