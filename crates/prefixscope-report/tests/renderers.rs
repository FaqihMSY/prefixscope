use std::collections::BTreeMap;

use chrono::{Duration, TimeZone, Utc};
use prefixscope_core::{
    CacheUsage, CostEstimate, DivergencePoint, RuleFinding, SegmentKind, SessionReport, Severity,
    TurnReport,
};
use prefixscope_report::{
    RenderOptions, ReportFormat, render_html, render_json, render_markdown, render_report,
    render_sarif, render_summary, render_terminal,
};
use serde_json::Value;

fn sample_busted_report() -> SessionReport {
    let t0_ts = Utc.timestamp_opt(1_767_200_000, 0).single().unwrap();
    let mut findings_by_code = BTreeMap::new();
    findings_by_code.insert("PS001".to_string(), 1);
    findings_by_code.insert("PS002".to_string(), 1);

    SessionReport {
        session_id: "sess-report-test".to_string(),
        provider: "anthropic".to_string(),
        model: "claude-sonnet-4-5".to_string(),
        total_turns: 3,
        total_input_tokens: 9600,
        total_survived_cached_tokens: 3000,
        total_busted_tokens: 6100,
        overall_expected_hit_rate: 0.45,
        overall_actual_hit_rate: Some(0.42),
        total_estimated_input_usd: 0.032,
        total_wasted_usd: 0.021,
        total_saved_usd: 0.008,
        findings_by_code,
        turns: vec![
            TurnReport {
                turn_index: 0,
                timestamp: t0_ts,
                elapsed_since_prev_seconds: None,
                ttl_expired: false,
                prev_total_tokens: 0,
                curr_total_tokens: 3000,
                prev_cacheable_tokens: 0,
                matched_prefix_tokens: 0,
                survived_cached_tokens: 0,
                busted_tokens: 0,
                potential_hit_rate: 0.0,
                expected_hit_rate: 0.0,
                actual_hit_rate: Some(0.0),
                divergence: None,
                cost: CostEstimate {
                    estimated_input_usd: 0.011,
                    wasted_usd: 0.0,
                    saved_usd: 0.0,
                },
                usage: Some(CacheUsage {
                    total_input_tokens: 3000,
                    cache_read_tokens: 0,
                    cache_write_tokens: 3000,
                    output_tokens: 100,
                }),
                findings: Vec::new(),
                source_file: None,
                source_line: None,
            },
            TurnReport {
                turn_index: 1,
                timestamp: t0_ts + Duration::seconds(15),
                elapsed_since_prev_seconds: Some(15),
                ttl_expired: false,
                prev_total_tokens: 3000,
                curr_total_tokens: 3200,
                prev_cacheable_tokens: 3000,
                matched_prefix_tokens: 120,
                survived_cached_tokens: 0,
                busted_tokens: 3000,
                potential_hit_rate: 0.9375,
                expected_hit_rate: 0.0,
                actual_hit_rate: Some(0.0),
                divergence: Some(DivergencePoint {
                    byte_offset: 340,
                    token_offset: 120,
                    json_path: "$.tools[0].input_schema.properties.state".to_string(),
                    segment_kind: SegmentKind::Tools,
                    before_snippet: "key `query` (pos 0)".to_string(),
                    after_snippet: "key `state` (pos 0)".to_string(),
                }),
                cost: CostEstimate {
                    estimated_input_usd: 0.012,
                    wasted_usd: 0.0105,
                    saved_usd: 0.0,
                },
                usage: Some(CacheUsage {
                    total_input_tokens: 3200,
                    cache_read_tokens: 0,
                    cache_write_tokens: 3100,
                    output_tokens: 90,
                }),
                findings: vec![RuleFinding {
                    rule_code: "PS002".to_string(),
                    rule_name: "nondeterministic-tool-ordering".to_string(),
                    severity: Severity::Error,
                    json_path: "$.tools[0].input_schema.properties.state".to_string(),
                    explanation: "MCP tool JSON keys drifted in order.".to_string(),
                    remediation: "Enable `prefixscope proxy --stabilize`.".to_string(),
                    estimated_wasted_tokens: 3000,
                }],
                source_file: None,
                source_line: None,
            },
            TurnReport {
                turn_index: 2,
                timestamp: t0_ts + Duration::seconds(30),
                elapsed_since_prev_seconds: Some(15),
                ttl_expired: false,
                prev_total_tokens: 3200,
                curr_total_tokens: 3400,
                prev_cacheable_tokens: 3100,
                matched_prefix_tokens: 180,
                survived_cached_tokens: 0,
                busted_tokens: 3100,
                potential_hit_rate: 0.91,
                expected_hit_rate: 0.0,
                actual_hit_rate: Some(0.0),
                divergence: Some(DivergencePoint {
                    byte_offset: 610,
                    token_offset: 180,
                    json_path: "$.system[0].text".to_string(),
                    segment_kind: SegmentKind::System,
                    before_snippet: "Clock: 2026-12-30T08:00:00Z".to_string(),
                    after_snippet: "Clock: 2026-12-30T08:00:30Z".to_string(),
                }),
                cost: CostEstimate {
                    estimated_input_usd: 0.012,
                    wasted_usd: 0.0105,
                    saved_usd: 0.0,
                },
                usage: None,
                findings: vec![RuleFinding {
                    rule_code: "PS001".to_string(),
                    rule_name: "volatile-timestamp-in-prefix".to_string(),
                    severity: Severity::Error,
                    json_path: "$.system[0].text".to_string(),
                    explanation: "Volatile timestamp changed in system prompt.".to_string(),
                    remediation: "Remove timestamps from system prompt.".to_string(),
                    estimated_wasted_tokens: 3100,
                }],
                source_file: None,
                source_line: None,
            },
        ],
    }
}

#[test]
fn terminal_renderer_includes_kpis_ascii_bars_divergence_paths_and_monthly_savings() {
    let report = sample_busted_report();
    let opts = RenderOptions {
        trace_path: Some("fixtures/busted_mcp_session.jsonl".to_string()),
        gate_passed: Some(false),
        gate_reasons: vec!["hit rate below 80%".to_string()],
        ..RenderOptions::default()
    };
    let text = render_terminal(&report, &opts);
    assert!(text.contains("prefixscope KV-Cache Audit Scorecard"));
    assert!(text.contains("Projected Savings"));
    assert!(text.contains("COLD START"));
    assert!(text.contains("$.tools[0].input_schema.properties.state"));
    assert!(text.contains("PS002"));
    assert!(text.contains("PS001"));
    assert!(text.contains("CI GATE  : FAIL"));
}

#[test]
fn json_renderer_round_trips_session_report_and_gate_metadata() {
    let report = sample_busted_report();
    let plain = render_json(&report, &RenderOptions::default());
    let decoded: SessionReport = serde_json::from_str(&plain).expect("valid SessionReport JSON");
    assert_eq!(decoded.session_id, "sess-report-test");

    let gated = render_json(
        &report,
        &RenderOptions {
            gate_passed: Some(false),
            gate_reasons: vec!["PS002 forbidden".to_string()],
            min_hit_rate: Some(0.80),
            max_wasted_usd: Some(0.01),
            ..RenderOptions::default()
        },
    );
    let val: Value = serde_json::from_str(&gated).expect("valid gated JSON");
    assert_eq!(val["gate_passed"], false);
    assert_eq!(val["session_id"], "sess-report-test");
    assert_eq!(val["gate_reasons"][0], "PS002 forbidden");
}

#[test]
fn sarif_renderer_outputs_valid_sarif_2_1_0_schema_with_locations_and_rules() {
    let report = sample_busted_report();
    let opts = RenderOptions {
        trace_path: Some(r"fixtures\busted_mcp_session.jsonl".to_string()),
        ..RenderOptions::default()
    };
    let sarif_str = render_sarif(&report, &opts);
    let sarif: Value = serde_json::from_str(&sarif_str).expect("valid SARIF JSON");

    assert_eq!(sarif["version"], "2.1.0");
    assert_eq!(
        sarif["$schema"],
        "https://json.schemastore.org/sarif-2.1.0.json"
    );
    let run = &sarif["runs"][0];
    assert_eq!(run["tool"]["driver"]["name"], "prefixscope");
    assert_eq!(
        run["tool"]["driver"]["informationUri"],
        "https://github.com/FaqihMSY/prefixscope"
    );
    assert_eq!(
        run["tool"]["driver"]["rules"][0]["helpUri"],
        "https://github.com/FaqihMSY/prefixscope#ps001"
    );
    assert_eq!(run["tool"]["driver"]["rules"].as_array().unwrap().len(), 13);

    let results = run["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["ruleId"], "PS002");
    assert_eq!(results[0]["level"], "error");
    assert_eq!(
        results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
        "fixtures/busted_mcp_session.jsonl"
    );
    assert_eq!(
        results[0]["locations"][0]["physicalLocation"]["region"]["startLine"],
        2
    );
    assert_eq!(
        results[0]["locations"][0]["logicalLocations"][0]["name"],
        "$.tools[0].input_schema.properties.state"
    );
}

#[test]
fn markdown_renderer_outputs_pr_table_with_pass_fail_badges_and_findings() {
    let report = sample_busted_report();
    let md_fail = render_markdown(
        &report,
        &RenderOptions {
            gate_passed: Some(false),
            gate_reasons: vec!["forbidden rule PS002 triggered".to_string()],
            ..RenderOptions::default()
        },
    );
    assert!(md_fail.contains("**FAIL**"));
    assert!(md_fail.contains("| Metric | Value |"));
    assert!(md_fail.contains("| `PS002` |"));
    assert!(md_fail.contains("$.tools[0].input_schema.properties.state"));

    let md_pass = render_markdown(
        &report,
        &RenderOptions {
            gate_passed: Some(true),
            ..RenderOptions::default()
        },
    );
    assert!(md_pass.contains("**PASS**"));
}

#[test]
fn html_flamegraph_is_self_contained_zero_cdn_with_kpis_heatmap_and_inspector() {
    let report = sample_busted_report();
    let html = render_html(
        &report,
        &RenderOptions {
            trace_path: Some("fixtures/busted_mcp_session.jsonl".to_string()),
            ..RenderOptions::default()
        },
    );

    assert!(html.starts_with("<!DOCTYPE html>"));
    // Zero external scripts, stylesheets, or CDN URLs.
    assert!(!html.contains("<script src="));
    assert!(!html.contains("<link rel=\"stylesheet\""));
    assert!(!html.contains("cdn."));
    assert!(!html.contains("fonts.googleapis.com"));
    assert!(!html.contains("unpkg.com"));

    // Core UI elements & responsive rules present.
    assert!(html.contains("Prefix Stability Flamegraph"));
    assert!(html.contains("Overall Cache Hit Rate"));
    assert!(html.contains("Stabilize Savings Est."));
    assert!(html.contains("Per-Turn Prefix Stability Heatmap"));
    assert!(html.contains("Turn Inspector"));
    assert!(html.contains("data-theme=\"dark\""));
    assert!(html.contains("@media (max-width: 640px)"));
    assert!(html.contains("$.tools[0].input_schema.properties.state"));
    assert!(html.contains("PS002"));
    assert!(html.contains("PS001"));
}

#[test]
fn html_flamegraph_escapes_script_closing_tags_against_xss() {
    let mut report = sample_busted_report();
    report.session_id = "</script><img src=x onerror=alert(1)>".to_string();
    report.turns[1].divergence.as_mut().unwrap().before_snippet =
        "</script><script>alert(1)</script>".to_string();

    let html = render_html(&report, &RenderOptions::default());
    // Ensure the embedded JSON payload cannot close the `<script id="prefixscope-data">` tag.
    assert_eq!(html.matches("</script>").count(), 2);
    assert!(html.contains("\\u003c/script\\u003e"));
    assert!(!html.contains("<title>prefixscope: </script>"));
}

#[test]
fn render_summary_and_render_report_support_all_five_formats() {
    let report = sample_busted_report();
    for fmt in [
        ReportFormat::Terminal,
        ReportFormat::Json,
        ReportFormat::Sarif,
        ReportFormat::Markdown,
        ReportFormat::Html,
    ] {
        let out = render_summary(&report, fmt);
        assert!(!out.is_empty());
        let out2 = render_report(&report, fmt, &RenderOptions::default());
        assert_eq!(out, out2);
    }
}

// ============================================================================
// Compound Hardening Regression Tests (C2, C3, H3, H11, M5, L2)
// ============================================================================

#[test]
fn regression_c2_sarif_and_terminal_saturate_on_usize_and_u64_max() {
    let mut report = sample_busted_report();
    report.turns[1].turn_index = usize::MAX;
    report.turns[1].survived_cached_tokens = u64::MAX;
    report.turns[1].busted_tokens = u64::MAX;

    let term = render_terminal(&report, &RenderOptions::default());
    assert!(term.contains("prefixscope KV-Cache Audit Scorecard"));

    let sarif_str = render_sarif(&report, &RenderOptions::default());
    let sarif: Value = serde_json::from_str(&sarif_str).expect("valid sarif");
    let start_line =
        sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"]
            .as_u64()
            .expect("startLine");
    assert!(start_line >= 1);
}

#[test]
fn regression_c3_all_renderers_scrub_secrets_in_snippets_and_explanations() {
    let mut report = sample_busted_report();
    report.session_id = "sess-ghp_SecretToken1234567890".to_string();
    let div = report.turns[1].divergence.as_mut().unwrap();
    div.before_snippet = "Authorization: Bearer sk-ant-secretSnippet111".to_string();
    div.after_snippet = "aws=AKIAIOSFODNN7EXAMPLE Basic dXNlcjpwYXNz".to_string();
    report.turns[1].findings[0].explanation =
        "Leaked key sk-proj-explanation99999 in prompt".to_string();

    let opts = RenderOptions {
        trace_path: Some("fixtures/trace.jsonl".to_string()),
        ..RenderOptions::default()
    };
    for fmt in [
        ReportFormat::Terminal,
        ReportFormat::Json,
        ReportFormat::Sarif,
        ReportFormat::Markdown,
        ReportFormat::Html,
    ] {
        let rendered = render_report(&report, fmt, &opts);
        for secret in [
            "ghp_SecretToken1234567890",
            "sk-ant-secretSnippet111",
            "AKIAIOSFODNN7EXAMPLE",
            "dXNlcjpwYXNz",
            "sk-proj-explanation99999",
        ] {
            assert!(
                !rendered.contains(secret),
                "format {fmt:?} leaked secret `{secret}`!"
            );
        }
    }
}

#[test]
fn regression_h3_no_absolute_path_leak_and_valid_rfc3986_sarif_uri() {
    let report = sample_busted_report();
    let opts = RenderOptions {
        trace_path: Some(r"D:\SecretUser\private_dir\my trace #1.jsonl".to_string()),
        ..RenderOptions::default()
    };

    let html = render_html(&report, &opts);
    assert!(!html.contains("SecretUser"));
    assert!(!html.contains(r"D:\"));
    assert!(!html.contains("D:/"));
    assert!(html.contains("prefixscope: Prefix Stability Flamegraph"));
    assert!(!html.contains("prefixscope —"));

    let sarif_str = render_sarif(&report, &opts);
    let sarif: Value = serde_json::from_str(&sarif_str).expect("sarif json");
    let uri = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]
        ["artifactLocation"]["uri"]
        .as_str()
        .expect("uri");
    assert_eq!(uri, "my%20trace%20%231.jsonl");
    assert!(!uri.contains(':'));
    assert!(!uri.contains('\\'));
}

#[test]
fn regression_h11_html_single_pass_template_injection_and_multi_session_row_idx() {
    let mut report = sample_busted_report();
    report.session_id = "__PAYLOAD_JSON__".to_string();

    let html = render_html(&report, &RenderOptions::default());
    // Single-pass substitution must leave `<title>prefixscope: __PAYLOAD_JSON__</title>` verbatim,
    // NEVER re-expanding the JSON payload into `<title>`!
    assert!(
        html.contains("<title>prefixscope: __PAYLOAD_JSON__</title>"),
        "chained .replace template injection detected!"
    );
    // Multi-session inspector must index rows by unique array position (`rowIdx` / `data-row`).
    assert!(html.contains("selectedRowIdx"));
    assert!(html.contains("data-row"));
}

#[test]
fn regression_m5_markdown_sanitizes_backticks_crlf_and_html_tags() {
    let mut report = sample_busted_report();
    report.turns[1].findings[0].json_path =
        "$.tools[`bad`]\r\n| <script>alert(1)</script>".to_string();
    report.turns[1].findings[0].remediation = "Fix `<img src=x>`\r\n| next".to_string();

    let md = render_markdown(&report, &RenderOptions::default());
    assert!(!md.contains("<script>"));
    assert!(!md.contains("<img src=x>"));
    assert!(!md.contains('\r'));
    assert!(md.contains("&lt;script&gt;"));
    assert!(md.contains("\\|"));
}

#[test]
fn regression_l2_sarif_uses_turn_source_file_and_source_line() {
    let mut report = sample_busted_report();
    report.turns[1].source_file = Some("logs/session part 2.jsonl".to_string());
    report.turns[1].source_line = Some(42);

    let sarif_str = render_sarif(&report, &RenderOptions::default());
    let sarif: Value = serde_json::from_str(&sarif_str).expect("sarif");
    let loc = &sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"];
    assert_eq!(
        loc["artifactLocation"]["uri"],
        "logs/session%20part%202.jsonl"
    );
    assert_eq!(loc["region"]["startLine"], 42);
}
