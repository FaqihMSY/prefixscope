use chrono::{DateTime, Duration};
use prefixscope_core::{CacheUsage, PrefixDiffEngine, PricingTable, RuleFinding};
use prefixscope_providers::{
    AnthropicProvider, GeminiProvider, OpenAiProvider, ProviderSpec, VllmProvider,
    build_normalized_turn,
};
use prefixscope_rules::{RuleRegistry, TurnDiffContext};
use serde_json::{Value, json};

fn ts(offset_secs: i64) -> DateTime<chrono::Utc> {
    DateTime::from_timestamp(1_767_100_000, 0).expect("ts") + Duration::seconds(offset_secs)
}

fn eval_pair(
    provider: &dyn ProviderSpec,
    req0: &Value,
    req1: &Value,
    delta_secs: i64,
) -> Vec<RuleFinding> {
    let t0 = build_normalized_turn(provider, 0, "rule-test", ts(0), req0, None, true);
    let t1 = build_normalized_turn(provider, 1, "rule-test", ts(delta_secs), req1, None, true);
    let align = provider.block_alignment(&t1.model);
    let pricing = PricingTable::builtin().lookup(provider.id(), &t1.model);
    let report = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
    let ctx = TurnDiffContext {
        prev_turn: Some(&t0),
        curr_turn: &t1,
        diff: &report,
        alignment: &align,
    };
    RuleRegistry::default_registry().evaluate(&ctx)
}

fn eval_single_turn(provider: &dyn ProviderSpec, req: &Value) -> Vec<RuleFinding> {
    let t0 = build_normalized_turn(provider, 0, "single-test", ts(0), req, None, true);
    let align = provider.block_alignment(&t0.model);
    let pricing = PricingTable::builtin().lookup(provider.id(), &t0.model);
    let report = PrefixDiffEngine::compare_turns(None, &t0, &align, &pricing);
    let ctx = TurnDiffContext {
        prev_turn: None,
        curr_turn: &t0,
        diff: &report,
        alignment: &align,
    };
    RuleRegistry::default_registry().evaluate(&ctx)
}

fn has_code(findings: &[RuleFinding], code: &str) -> bool {
    findings.iter().any(|f| f.rule_code == code)
}

fn assert_finding_complete(finding: &RuleFinding) {
    assert!(!finding.json_path.is_empty(), "json_path must be concrete");
    assert!(
        !finding.explanation.is_empty(),
        "explanation must be populated"
    );
    assert!(
        !finding.remediation.is_empty(),
        "remediation must be populated"
    );
}

fn large_stable_system() -> String {
    "You are an expert Rust compiler and distributed systems assistant. ".repeat(140)
}

// ============================================================================
// Healthy Multi-Turn Baselines (Zero False Positives)
// ============================================================================

#[test]
fn healthy_append_only_anthropic_session_triggers_zero_rules() {
    let provider = AnthropicProvider;
    let sys = large_stable_system();
    let tools = json!([
        {"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}
    ]);

    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "tools": tools,
        "system": [{"type": "text", "text": sys, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Review main.rs"}]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "tools": req0["tools"],
        "system": req0["system"],
        "messages": [
            {"role": "user", "content": "Review main.rs"},
            {"role": "assistant", "content": "All looks good."},
            {"role": "user", "content": "Now run tests at 2026-12-30T08:15:00Z"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 30);
    assert!(
        findings.is_empty(),
        "healthy append-only Anthropic turn must produce zero findings, got: {findings:?}"
    );
}

#[test]
fn healthy_append_only_openai_session_with_timestamp_in_new_user_msg_triggers_zero_rules() {
    let provider = OpenAiProvider;
    let sys = large_stable_system();
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "Start at 2026-12-30T08:00:00Z"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "Start at 2026-12-30T08:00:00Z"},
            {"role": "assistant", "content": "Started."},
            {"role": "user", "content": "Follow up at 2026-12-30T08:01:00Z with req 550e8400-e29b-41d4-a716-446655440000"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 60);
    assert!(
        findings.is_empty(),
        "timestamps appended to tail user messages must not trigger any rules, got: {findings:?}"
    );
}

// ============================================================================
// PS001: Volatile timestamp / UUID in prefix
// ============================================================================

#[test]
fn ps001_positive_iso_timestamp_in_system_prompt() {
    let provider = OpenAiProvider;
    let base = large_stable_system();
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": format!("Current UTC time: 2026-12-30T07:00:01Z\n{base}")},
            {"role": "user", "content": "Hi"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": format!("Current UTC time: 2026-12-30T07:00:19Z\n{base}")},
            {"role": "user", "content": "Hi"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 18);
    assert!(
        has_code(&findings, "PS001"),
        "expected PS001, got {findings:?}"
    );
    assert!(
        !has_code(&findings, "PS004"),
        "pure timestamp flip should not double-fire PS004"
    );
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS001")
        .expect("PS001");
    assert_finding_complete(f);
    assert_eq!(f.json_path, "$.messages[0].content");
    assert!(f.estimated_wasted_tokens >= 1024);
}

#[test]
fn ps001_positive_uuid_in_system_prompt() {
    let provider = AnthropicProvider;
    let base = large_stable_system();
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": format!("trace_id=550e8400-e29b-41d4-a716-446655440000\n{base}"),
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": format!("trace_id=6ba7b810-9dad-11d1-80b4-00c04fd430c8\n{base}"),
        "messages": [{"role": "user", "content": "Hi"}]
    });

    let findings = eval_pair(&provider, &req0, &req1, 10);
    assert!(
        has_code(&findings, "PS001"),
        "expected PS001 on UUID change, got {findings:?}"
    );
    assert!(!has_code(&findings, "PS004"));
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS001")
        .expect("PS001");
    assert_finding_complete(f);
    assert!(f.estimated_wasted_tokens > 1000);
}

#[test]
fn ps001_negative_static_timestamp_and_non_volatile_text_change() {
    let provider = OpenAiProvider;
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Release date: 2026-12-30T00:00:00Z. Mode: terse."},
            {"role": "user", "content": "Hi"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Release date: 2026-12-30T00:00:00Z. Mode: verbose."},
            {"role": "user", "content": "Hi"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 10);
    assert!(
        !has_code(&findings, "PS001"),
        "unchanged static date with non-volatile edit must not trigger PS001, got {findings:?}"
    );
}

// ============================================================================
// PS002: Non-deterministic JSON key ordering / tool array permutation
// ============================================================================

#[test]
fn ps002_positive_mcp_json_key_order_drift_in_tools() {
    let provider = AnthropicProvider;
    let req0: Value = serde_json::from_str(
        r#"{
            "model": "claude-sonnet-4-5",
            "tools": [
                {"name": "search", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}}
            ],
            "system": "System instructions",
            "messages": [{"role": "user", "content": "find docs"}]
        }"#,
    )
    .expect("json 0");
    let req1: Value = serde_json::from_str(
        r#"{
            "model": "claude-sonnet-4-5",
            "tools": [
                {"name": "search", "input_schema": {"type": "object", "properties": {"limit": {"type": "integer"}, "query": {"type": "string"}}}}
            ],
            "system": "System instructions",
            "messages": [{"role": "user", "content": "find docs"}, {"role": "assistant", "content": "ok"}]
        }"#,
    )
    .expect("json 1");

    let findings = eval_pair(&provider, &req0, &req1, 5);
    assert!(
        has_code(&findings, "PS002"),
        "expected PS002, got {findings:?}"
    );
    assert!(
        !has_code(&findings, "PS003"),
        "pure key reorder must not trigger PS003"
    );
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS002")
        .expect("PS002");
    assert_finding_complete(f);
    assert!(f.json_path.starts_with("$.tools[0]"));
    assert!(f.estimated_wasted_tokens > 0);
}

#[test]
fn ps002_positive_mcp_tool_array_permutation() {
    let provider = OpenAiProvider;
    let req0 = json!({
        "model": "gpt-4o",
        "tools": [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}
        ],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "tools": [
            {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
        ],
        "messages": [{"role": "user", "content": "hi"}]
    });

    let findings = eval_pair(&provider, &req0, &req1, 5);
    assert!(
        has_code(&findings, "PS002"),
        "expected PS002 on tool array permutation, got {findings:?}"
    );
    assert!(!has_code(&findings, "PS003"));
}

#[test]
fn ps002_negative_when_tool_actually_added() {
    let provider = OpenAiProvider;
    let req0 = json!({
        "model": "gpt-4o",
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "tools": [
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "bash"}}
        ],
        "messages": [{"role": "user", "content": "hi"}]
    });

    let findings = eval_pair(&provider, &req0, &req1, 5);
    assert!(!has_code(&findings, "PS002"));
    assert!(has_code(&findings, "PS003"));
}

// ============================================================================
// PS003: Mid-session tool addition/removal/mutation
// ============================================================================

#[test]
fn ps003_positive_mid_session_tool_added_and_removed() {
    let provider = AnthropicProvider;
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "tools": [
            {"name": "read_file", "input_schema": {"type": "object"}},
            {"name": "grep", "input_schema": {"type": "object"}}
        ],
        "system": large_stable_system(),
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req_added = json!({
        "model": "claude-sonnet-4-5",
        "tools": [
            {"name": "read_file", "input_schema": {"type": "object"}},
            {"name": "grep", "input_schema": {"type": "object"}},
            {"name": "deploy", "input_schema": {"type": "object"}}
        ],
        "system": req0["system"],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req_removed = json!({
        "model": "claude-sonnet-4-5",
        "tools": [
            {"name": "read_file", "input_schema": {"type": "object"}}
        ],
        "system": req0["system"],
        "messages": [{"role": "user", "content": "hi"}]
    });

    let f_add = eval_pair(&provider, &req0, &req_added, 10);
    assert!(
        has_code(&f_add, "PS003"),
        "expected PS003 on tool add, got {f_add:?}"
    );
    assert!(!has_code(&f_add, "PS002"));
    assert_finding_complete(
        f_add
            .iter()
            .find(|f| f.rule_code == "PS003")
            .expect("PS003"),
    );

    let f_rem = eval_pair(&provider, &req0, &req_removed, 10);
    assert!(
        has_code(&f_rem, "PS003"),
        "expected PS003 on tool remove, got {f_rem:?}"
    );
    assert!(!has_code(&f_rem, "PS002"));
}

#[test]
fn ps003_negative_when_tools_stay_fixed() {
    let provider = AnthropicProvider;
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
        "system": "Stable system",
        "messages": [{"role": "user", "content": "turn 0"}]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
        "system": "Stable system",
        "messages": [
            {"role": "user", "content": "turn 0"},
            {"role": "assistant", "content": "reply 0"},
            {"role": "user", "content": "turn 1"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 10);
    assert!(!has_code(&findings, "PS003"));
}

// ============================================================================
// PS004: Dynamic context prepended or injected into system prompt
// ============================================================================

#[test]
fn ps004_positive_rag_context_prepended_to_system_prompt() {
    let provider = AnthropicProvider;
    let base = large_stable_system();
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": base,
        "messages": [{"role": "user", "content": "Explain caching"}]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": format!("[Retrieved RAG Memory: open_files=src/diff.rs, git_branch=main]\n\n{base}"),
        "messages": [
            {"role": "user", "content": "Explain caching"},
            {"role": "assistant", "content": "KV cache reuses prefixes."},
            {"role": "user", "content": "What about OpenAI?"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 15);
    assert!(
        has_code(&findings, "PS004"),
        "expected PS004, got {findings:?}"
    );
    assert!(!has_code(&findings, "PS001"));
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS004")
        .expect("PS004");
    assert_finding_complete(f);
    assert!(f.explanation.contains("prepended"));
    assert_eq!(f.json_path, "$.system");
    assert!(f.estimated_wasted_tokens > 1000);
}

#[test]
fn ps004_negative_when_rag_context_appended_to_messages_tail() {
    let provider = OpenAiProvider;
    let base = large_stable_system();
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": base},
            {"role": "user", "content": "Explain caching"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": base},
            {"role": "user", "content": "Explain caching"},
            {"role": "assistant", "content": "KV cache reuses prefixes."},
            {"role": "user", "content": "[RAG context: open_files=src/diff.rs]\nWhat about OpenAI?"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 15);
    assert!(
        !has_code(&findings, "PS004"),
        "tail-appended RAG must not trigger PS004: {findings:?}"
    );
}

// ============================================================================
// PS005: Historical message in-place mutation
// ============================================================================

#[test]
fn ps005_positive_tool_result_pending_to_completed_mutation() {
    let provider = AnthropicProvider;
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": large_stable_system(),
        "messages": [
            {"role": "user", "content": "Run cargo test"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "cargo test"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "status: pending"}]}
        ]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": req0["system"],
        "messages": [
            {"role": "user", "content": "Run cargo test"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "cargo test"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "status: completed (42 passed)"}]},
            {"role": "assistant", "content": "All tests passed."}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 12);
    assert!(
        has_code(&findings, "PS005"),
        "expected PS005, got {findings:?}"
    );
    assert!(
        !has_code(&findings, "PS008"),
        "in-place edit must not trigger PS008"
    );
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS005")
        .expect("PS005");
    assert_finding_complete(f);
    assert_eq!(f.json_path, "$.messages[2].content[0].content");
    assert!(f.estimated_wasted_tokens > 0);
}

#[test]
fn ps005_negative_append_only_status_update() {
    let provider = AnthropicProvider;
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": "Stable system",
        "messages": [
            {"role": "user", "content": "Run cargo test"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "status: pending"}]}
        ]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": "Stable system",
        "messages": [
            {"role": "user", "content": "Run cargo test"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "status: pending"}]},
            {"role": "user", "content": "Update: tu_1 status is now completed"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 12);
    assert!(!has_code(&findings, "PS005"));
}

// ============================================================================
// PS006: Cache TTL expiry
// ============================================================================

#[test]
fn ps006_positive_anthropic_5m_ttl_expired() {
    let provider = AnthropicProvider;
    let sys = large_stable_system();
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": sys, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "First"}]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": req0["system"],
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "Back after 7 minutes"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 420);
    assert!(
        has_code(&findings, "PS006"),
        "expected PS006 after 420s > 300s TTL, got {findings:?}"
    );
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS006")
        .expect("PS006");
    assert_finding_complete(f);
    assert!(f.estimated_wasted_tokens >= 1024);
}

#[test]
fn ps006_negative_within_5m_and_1h_ttl_and_vllm() {
    let anth = AnthropicProvider;
    let sys = large_stable_system();

    let req_1h_0 = json!({
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": sys, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "messages": [{"role": "user", "content": "First"}]
    });
    let req_1h_1 = json!({
        "model": "claude-sonnet-4-5",
        "system": req_1h_0["system"],
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Ok"},
            {"role": "user", "content": "After 25 minutes"}
        ]
    });
    let findings_1h = eval_pair(&anth, &req_1h_0, &req_1h_1, 1500);
    assert!(
        !has_code(&findings_1h, "PS006"),
        "1500s < 3600s must not fire PS006"
    );

    let vllm = VllmProvider::new(16);
    let req_v0 =
        json!({"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "hi"}]});
    let req_v1 = json!({"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]});
    let findings_vllm = eval_pair(&vllm, &req_v0, &req_v1, 9999);
    assert!(
        !has_code(&findings_vllm, "PS006"),
        "vLLM has no fixed wall-clock TTL"
    );
}

// ============================================================================
// PS007: Cache breakpoint below min threshold or exceeding max breakpoints
// ============================================================================

#[test]
fn ps007_positive_breakpoint_below_model_min_threshold() {
    let provider = AnthropicProvider;
    let req = json!({
        "model": "claude-3-5-haiku",
        "system": [
            {"type": "text", "text": "Short prompt well below 2048 tokens.", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": "Hi"}]
    });

    let findings = eval_single_turn(&provider, &req);
    assert!(
        has_code(&findings, "PS007"),
        "expected PS007 below 2048 threshold, got {findings:?}"
    );
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS007")
        .expect("PS007");
    assert_finding_complete(f);
    assert_eq!(f.json_path, "$.system[0]");
    assert!(f.explanation.contains("2048"));
}

#[test]
fn ps007_positive_exceeds_anthropic_4_breakpoint_limit() {
    let provider = AnthropicProvider;
    let chunk = "stable reusable prefix text ".repeat(320); // ~1300 tokens each
    let req = json!({
        "model": "claude-sonnet-4-5",
        "system": [
            {"type": "text", "text": chunk, "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "m0", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [{"type": "text", "text": "m1", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "m2", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [{"type": "text", "text": "m3", "cache_control": {"type": "ephemeral"}}]}
        ]
    });

    let findings = eval_single_turn(&provider, &req);
    assert!(
        has_code(&findings, "PS007"),
        "expected PS007 for 5 breakpoints, got {findings:?}"
    );
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS007")
        .expect("PS007");
    assert_finding_complete(f);
    assert_eq!(f.json_path, "$.messages[3].content[0]");
    assert!(f.explanation.contains("limit of 4"));
}

#[test]
fn ps007_negative_valid_breakpoints_above_threshold_and_within_cap() {
    let provider = AnthropicProvider;
    let req = json!({
        "model": "claude-sonnet-4-5",
        "system": [
            {"type": "text", "text": large_stable_system(), "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]}
        ]
    });

    let findings = eval_single_turn(&provider, &req);
    assert!(
        !has_code(&findings, "PS007"),
        "valid 2 breakpoints >= 1024 must not fire PS007: {findings:?}"
    );
}

// ============================================================================
// PS008: Destructive history compaction / sliding-window truncation
// ============================================================================

#[test]
fn ps008_positive_destructive_truncation_and_sliding_window() {
    let provider = OpenAiProvider;
    let sys = large_stable_system();
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "Msg 1"},
            {"role": "assistant", "content": "Ans 1"},
            {"role": "user", "content": "Msg 2"},
            {"role": "assistant", "content": "Ans 2"}
        ]
    });
    // Truncated from 4 non-system messages down to 2 (summarized).
    let req_truncated = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "Compacted summary of turns 1-2"},
            {"role": "user", "content": "Msg 3"}
        ]
    });
    let f_trunc = eval_pair(&provider, &req0, &req_truncated, 20);
    assert!(
        has_code(&f_trunc, "PS008"),
        "expected PS008 on truncation, got {f_trunc:?}"
    );
    assert!(
        !has_code(&f_trunc, "PS005"),
        "compaction must not double-fire PS005"
    );
    assert_finding_complete(
        f_trunc
            .iter()
            .find(|f| f.rule_code == "PS008")
            .expect("PS008"),
    );

    // Sliding window keeping same length (4) by dropping oldest 2 messages and pushing 2 new ones.
    let req_sliding = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "Msg 2"},
            {"role": "assistant", "content": "Ans 2"},
            {"role": "user", "content": "Msg 3"},
            {"role": "assistant", "content": "Ans 3"}
        ]
    });
    let f_slide = eval_pair(&provider, &req0, &req_sliding, 20);
    assert!(
        has_code(&f_slide, "PS008"),
        "expected PS008 on sliding window eviction, got {f_slide:?}"
    );
    assert!(!has_code(&f_slide, "PS005"));
}

#[test]
fn ps008_positive_head_summary_overwrite_compaction() {
    let provider = AnthropicProvider;
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": "Stable system",
        "messages": [
            {"role": "user", "content": "Initial task specification"},
            {"role": "assistant", "content": "Understood"}
        ]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": "Stable system",
        "messages": [
            {"role": "user", "content": "<summary>Summary of previous conversation: initial task</summary>"},
            {"role": "assistant", "content": "Continuing from summary"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 15);
    assert!(
        has_code(&findings, "PS008"),
        "expected PS008 on head summary overwrite, got {findings:?}"
    );
    assert!(!has_code(&findings, "PS005"));
}

#[test]
fn ps008_negative_append_only_summary_handoff() {
    let provider = OpenAiProvider;
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Stable system"},
            {"role": "user", "content": "Msg 1"},
            {"role": "assistant", "content": "Ans 1"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Stable system"},
            {"role": "user", "content": "Msg 1"},
            {"role": "assistant", "content": "Ans 1"},
            {"role": "user", "content": "Conversation summary checkpoint appended at tail."}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 15);
    assert!(
        !has_code(&findings, "PS008"),
        "append-only summary must not trigger PS008: {findings:?}"
    );
}

// ============================================================================
// Compound Hardening Regression Tests (C7, H1, H5, H7, H8, H9, M5, L4)
// ============================================================================

#[test]
fn regression_c7_ps007_skips_inferred_breakpoints() {
    use prefixscope_core::{CacheBreakpoint, NormalizedTurn, PrefixSegment, SegmentKind};

    let provider = AnthropicProvider;
    let align = provider.block_alignment("claude-sonnet-4-5");
    let pricing = PricingTable::builtin().lookup("anthropic", "claude-sonnet-4-5");

    let inferred_turn = NormalizedTurn {
        turn_index: 0,
        session_id: "passive-cc".to_string(),
        provider: "anthropic".to_string(),
        model: "claude-sonnet-4-5".to_string(),
        timestamp: ts(0),
        segments: vec![PrefixSegment::from_value(
            SegmentKind::Messages,
            "$.messages",
            json!([{"role": "user", "content": "Short passive message"}]),
        )],
        cache_breakpoints: vec![CacheBreakpoint {
            segment_kind: SegmentKind::Messages,
            json_path: "$.cache_control".to_string(),
            token_offset: 25,
            ttl_seconds: Some(300),
            inferred: true,
        }],
        ttl_seconds: Some(300),
        usage: None,
        raw_request: None,
        partial_prefix: true,
        source_file: None,
        source_line: None,
    };

    let diff = PrefixDiffEngine::compare_turns(None, &inferred_turn, &align, &pricing);
    let ctx = TurnDiffContext {
        prev_turn: None,
        curr_turn: &inferred_turn,
        diff: &diff,
        alignment: &align,
    };
    let findings = RuleRegistry::default_registry().evaluate(&ctx);
    assert!(
        !has_code(&findings, "PS007"),
        "inferred passive-log breakpoint must not fire PS007: {findings:?}"
    );
}

#[test]
fn regression_h1_removed_tools_segment_fires_ps003_not_ps004() {
    let provider = AnthropicProvider;
    let sys = large_stable_system();
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
        "system": sys,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": sys,
        "messages": [{"role": "user", "content": "hi"}]
    });

    let findings = eval_pair(&provider, &req0, &req1, 10);
    assert!(
        has_code(&findings, "PS003"),
        "removing entire tools segment must fire PS003, got {findings:?}"
    );
    assert!(
        !has_code(&findings, "PS004"),
        "removing tools must NOT misclassify as PS004, got {findings:?}"
    );
}

#[test]
fn regression_h5_sliding_anthropic_cache_control_triggers_zero_ps005() {
    let provider = AnthropicProvider;
    let sys = large_stable_system();
    let req0 = json!({
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": sys, "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Step 1", "cache_control": {"type": "ephemeral"}}]}
        ]
    });
    let req1 = json!({
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": sys, "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Step 1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Done 1"}]},
            {"role": "user", "content": [{"type": "text", "text": "Step 2", "cache_control": {"type": "ephemeral"}}]}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 12);
    assert!(
        findings.is_empty(),
        "sliding Anthropic cache_control must trigger zero findings, got {findings:?}"
    );
}

#[test]
fn regression_h7_hash_only_triggers_ps005_and_ps008_without_text() {
    use prefixscope_core::{NormalizedTurn, PrefixSegment, SegmentKind};

    let align = OpenAiProvider.block_alignment("gpt-4o");
    let pricing = PricingTable::builtin().lookup("openai", "gpt-4o");

    let strip = |seg: PrefixSegment| PrefixSegment {
        value: Value::Null,
        canonical_bytes: String::new(),
        ..seg
    };
    let make_hash_turn = |idx: usize, msgs: Value| NormalizedTurn {
        turn_index: idx,
        session_id: "h7-hash".to_string(),
        provider: "openai".to_string(),
        model: "gpt-4o".to_string(),
        timestamp: ts((idx as i64) * 10),
        segments: vec![
            strip(PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!(large_stable_system()),
            )),
            strip(PrefixSegment::from_value(
                SegmentKind::Messages,
                "$.messages",
                msgs,
            )),
        ],
        cache_breakpoints: Vec::new(),
        ttl_seconds: Some(300),
        usage: None,
        raw_request: None,
        partial_prefix: false,
        source_file: None,
        source_line: None,
    };

    let t0 = make_hash_turn(
        0,
        json!([
            {"role": "user", "content": "msg 0"},
            {"role": "user", "content": "msg 1 pending"}
        ]),
    );
    let t1_mut = make_hash_turn(
        1,
        json!([
            {"role": "user", "content": "msg 0"},
            {"role": "user", "content": "msg 1 completed"},
            {"role": "assistant", "content": "done"}
        ]),
    );
    let diff_mut = PrefixDiffEngine::compare_turns(Some(&t0), &t1_mut, &align, &pricing);
    let f_mut = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: Some(&t0),
        curr_turn: &t1_mut,
        diff: &diff_mut,
        alignment: &align,
    });
    assert!(
        has_code(&f_mut, "PS005"),
        "expected PS005 in hash-only mode, got {f_mut:?}"
    );
    assert!(!has_code(&f_mut, "PS008"));

    let t1_trunc = make_hash_turn(1, json!([{"role": "user", "content": "msg 0"}]));
    let diff_trunc = PrefixDiffEngine::compare_turns(Some(&t0), &t1_trunc, &align, &pricing);
    let f_trunc = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: Some(&t0),
        curr_turn: &t1_trunc,
        diff: &diff_trunc,
        alignment: &align,
    });
    assert!(
        has_code(&f_trunc, "PS008"),
        "expected PS008 on hash-only truncation, got {f_trunc:?}"
    );
    assert!(!has_code(&f_trunc, "PS005"));
}

#[test]
fn regression_h8_ps001_ignores_static_date_mac_ipv6_and_invalid_time() {
    let provider = OpenAiProvider;

    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Release: 2026-01-01. Status: alpha"},
            {"role": "user", "content": "hi"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Release: 2026-01-01. Status: beta (checked 2026-12-30)"},
            {"role": "user", "content": "hi"}
        ]
    });
    let f_static = eval_pair(&provider, &req0, &req1, 10);
    assert!(
        !has_code(&f_static, "PS001"),
        "unchanged static date + appended date must not trigger PS001: {f_static:?}"
    );

    for (before, after) in [
        (
            "NIC aa:12:34:56:bb:cc active",
            "NIC aa:12:34:57:bb:cc active",
        ),
        (
            "Host 2001:db8:12:34:56::1 ready",
            "Host 2001:db8:12:34:57::1 ready",
        ),
        ("Code 99:99:99 ok", "Code 88:88:88 ok"),
    ] {
        let r0 = json!({"model": "gpt-4o", "messages": [{"role": "system", "content": before}, {"role": "user", "content": "hi"}]});
        let r1 = json!({"model": "gpt-4o", "messages": [{"role": "system", "content": after}, {"role": "user", "content": "hi"}]});
        let findings = eval_pair(&provider, &r0, &r1, 5);
        assert!(
            !has_code(&findings, "PS001"),
            "non-timestamp `{before}` -> `{after}` must not trigger PS001: {findings:?}"
        );
    }

    let m0 = json!({"model": "gpt-4o", "messages": [{"role": "system", "content": "Release: 2026-01-01. Now: 2026-12-30T07:00:01Z"}, {"role": "user", "content": "hi"}]});
    let m1 = json!({"model": "gpt-4o", "messages": [{"role": "system", "content": "Release: 2026-01-01. Now: 2026-12-30T07:00:59Z"}, {"role": "user", "content": "hi"}]});
    let f_mut = eval_pair(&provider, &m0, &m1, 58);
    let ps1 = f_mut
        .iter()
        .find(|f| f.rule_code == "PS001")
        .expect("expected PS001 on real mutated timestamp");
    assert!(ps1.explanation.contains("2026-12-30T07:00:01Z"));
    assert!(ps1.explanation.contains("2026-12-30T07:00:59Z"));
}

#[test]
fn regression_h9_ps006_skips_uncacheable_and_actual_hits_and_checks_mixed_anthropic_ttl() {
    use prefixscope_core::CacheUsage;

    let oai = OpenAiProvider;
    let short0 = json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]});
    let short1 = json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]});
    let f_short = eval_pair(&oai, &short0, &short1, 600);
    assert!(
        !has_code(&f_short, "PS006"),
        "uncacheable prompt (prev_cacheable_tokens == 0) must not fire PS006: {f_short:?}"
    );

    let sys = large_stable_system();
    let big0 = json!({"model": "gpt-4o", "messages": [{"role": "system", "content": sys}, {"role": "user", "content": "hi"}]});
    let big1 = json!({"model": "gpt-4o", "messages": [{"role": "system", "content": sys}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]});
    let t0 = build_normalized_turn(&oai, 0, "hit", ts(0), &big0, None, true);
    let mut t1 = build_normalized_turn(&oai, 1, "hit", ts(600), &big1, None, true);
    t1.usage = Some(CacheUsage {
        total_input_tokens: 2000,
        cache_read_tokens: 1536,
        cache_write_tokens: 0,
        output_tokens: 20,
    });
    let align_oai = oai.block_alignment("gpt-4o");
    let pricing_oai = PricingTable::builtin().lookup("openai", "gpt-4o");
    let diff_hit = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align_oai, &pricing_oai);
    let f_hit = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: Some(&t0),
        curr_turn: &t1,
        diff: &diff_hit,
        alignment: &align_oai,
    });
    assert!(
        !has_code(&f_hit, "PS006"),
        "actual cache_read_tokens > 0 must suppress PS006: {f_hit:?}"
    );

    let anth = AnthropicProvider;
    let align_anth = anth.block_alignment("claude-sonnet-4-5");
    let pricing_anth = PricingTable::builtin().lookup("anthropic", "claude-sonnet-4-5");
    let block_a = "First stable cache tier content block alpha. ".repeat(180);
    let block_b = "Second cache tier content block beta. ".repeat(180);
    let mixed0 = json!({
        "model": "claude-sonnet-4-5",
        "system": [
            {"type": "text", "text": block_a, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            {"type": "text", "text": block_b, "cache_control": {"type": "ephemeral", "ttl": "5m"}}
        ],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let mixed1 = json!({
        "model": "claude-sonnet-4-5",
        "system": mixed0["system"],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "after 10 minutes"}
        ]
    });
    let mt0 = build_normalized_turn(&anth, 0, "mix", ts(0), &mixed0, None, true);
    let mt1 = build_normalized_turn(&anth, 1, "mix", ts(600), &mixed1, None, true);
    let diff_mix = PrefixDiffEngine::compare_turns(Some(&mt0), &mt1, &align_anth, &pricing_anth);
    assert!(diff_mix.ttl_expired);
    assert!(
        diff_mix.survived_cached_tokens >= 1024 && diff_mix.busted_tokens > 0,
        "1h breakpoint must survive while 5m breakpoint expires: survived={}, busted={}",
        diff_mix.survived_cached_tokens,
        diff_mix.busted_tokens
    );
    let f_mix = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: Some(&mt0),
        curr_turn: &mt1,
        diff: &diff_mix,
        alignment: &align_anth,
    });
    let ps6 = f_mix
        .iter()
        .find(|f| f.rule_code == "PS006")
        .expect("expected PS006 for expired 5m breakpoint");
    assert!(ps6.explanation.contains("300s"), "got: {}", ps6.explanation);
    assert_eq!(ps6.json_path, "$.system[1]");
}

#[test]
fn regression_m5_ps007_overflow_waste_uses_uncached_tail_only() {
    use prefixscope_core::{CacheBreakpoint, NormalizedTurn, SegmentKind};

    let provider = AnthropicProvider;
    let align = provider.block_alignment("claude-sonnet-4-5");
    let pricing = PricingTable::builtin().lookup("anthropic", "claude-sonnet-4-5");

    let turn = NormalizedTurn {
        turn_index: 0,
        session_id: "m5".to_string(),
        provider: "anthropic".to_string(),
        model: "claude-sonnet-4-5".to_string(),
        timestamp: ts(0),
        segments: Vec::new(),
        cache_breakpoints: vec![
            CacheBreakpoint {
                segment_kind: SegmentKind::Tools,
                json_path: "$.tools[0]".into(),
                token_offset: 1200,
                ttl_seconds: Some(300),
                inferred: false,
            },
            CacheBreakpoint {
                segment_kind: SegmentKind::System,
                json_path: "$.system[0]".into(),
                token_offset: 2000,
                ttl_seconds: Some(300),
                inferred: false,
            },
            CacheBreakpoint {
                segment_kind: SegmentKind::Messages,
                json_path: "$.messages[0]".into(),
                token_offset: 3000,
                ttl_seconds: Some(300),
                inferred: false,
            },
            CacheBreakpoint {
                segment_kind: SegmentKind::Messages,
                json_path: "$.messages[1]".into(),
                token_offset: 4000,
                ttl_seconds: Some(300),
                inferred: false,
            },
            CacheBreakpoint {
                segment_kind: SegmentKind::Messages,
                json_path: "$.messages[2]".into(),
                token_offset: 4200,
                ttl_seconds: Some(300),
                inferred: false,
            },
        ],
        ttl_seconds: Some(300),
        usage: None,
        raw_request: None,
        partial_prefix: false,
        source_file: None,
        source_line: None,
    };

    let diff = PrefixDiffEngine::compare_turns(None, &turn, &align, &pricing);
    let findings = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: None,
        curr_turn: &turn,
        diff: &diff,
        alignment: &align,
    });
    let ps7 = findings
        .iter()
        .find(|f| f.rule_code == "PS007")
        .expect("PS007");
    assert_eq!(ps7.estimated_wasted_tokens, 200);
}

#[test]
fn regression_l4_ps008_detects_compaction_preserving_message_zero() {
    let provider = OpenAiProvider;
    let req0 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": large_stable_system()},
            {"role": "user", "content": "Original task prompt (preserved)"},
            {"role": "assistant", "content": "Detailed step 1"},
            {"role": "user", "content": "Detailed step 2"}
        ]
    });
    let req1 = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": large_stable_system()},
            {"role": "user", "content": "Original task prompt (preserved)"},
            {"role": "assistant", "content": "<summary>Compacted summary of previous conversation</summary>"},
            {"role": "user", "content": "Continue with step 3"}
        ]
    });

    let findings = eval_pair(&provider, &req0, &req1, 20);
    assert!(
        has_code(&findings, "PS008"),
        "compaction preserving messages[0] and summarizing messages[1..] must fire PS008: {findings:?}"
    );
    assert!(!has_code(&findings, "PS005"));
}

#[test]
fn ps011_detects_model_switch_on_unchanged_prefix() {
    let req = json!({"model":"claude-sonnet-4-5","system":large_stable_system(),"messages":[{"role":"user","content":"hi"}]});
    let mut next = req.clone();
    next["model"] = json!("claude-haiku-4-5");
    let findings = eval_pair(&AnthropicProvider, &req, &next, 1);
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS011")
        .expect("model switch");
    assert_eq!(f.json_path, "$.model");
    assert!(f.estimated_wasted_tokens > 0);
    assert!(has_code(
        &eval_pair(&AnthropicProvider, &next, &req, 1),
        "PS011"
    ));
    assert!(!has_code(
        &eval_pair(&AnthropicProvider, &req, &req, 1),
        "PS011"
    ));
    assert!(!has_code(
        &eval_single_turn(&AnthropicProvider, &next),
        "PS011"
    ));
}

#[test]
fn ps011_skips_different_sessions() {
    let a = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]});
    let b = json!({"model":"gpt-4o-mini","messages":a["messages"]});
    let t0 = build_normalized_turn(&OpenAiProvider, 0, "a", ts(0), &a, None, true);
    let t1 = build_normalized_turn(&OpenAiProvider, 1, "b", ts(1), &b, None, true);
    let align = OpenAiProvider.block_alignment(&t1.model);
    let pricing = PricingTable::builtin().lookup("openai", &t1.model);
    let diff = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
    assert!(!has_code(
        &RuleRegistry::default_registry().evaluate(&TurnDiffContext {
            prev_turn: Some(&t0),
            curr_turn: &t1,
            diff: &diff,
            alignment: &align
        }),
        "PS011"
    ));
}

#[test]
fn ps012_reports_only_permutations() {
    let a = json!({"model":"claude-sonnet-4-5","system":"Files:\n- a.rs\n- b.rs\n- b.rs","messages":[{"role":"user","content":"hi"}]});
    let mut b = a.clone();
    b["system"] = json!("Files:\n- b.rs\n- a.rs\n- b.rs");
    let f = eval_pair(&AnthropicProvider, &a, &b, 1);
    assert!(has_code(&f, "PS012"), "{f:?}");
    assert!(!has_code(&f, "PS004"));
    b["system"] = json!("Files:\n- b.rs\n- a.rs\n- a.rs");
    let f = eval_pair(&AnthropicProvider, &a, &b, 1);
    assert!(!has_code(&f, "PS012"));
    assert!(has_code(&f, "PS004"));
    assert!(!has_code(
        &eval_pair(&AnthropicProvider, &a, &a, 1),
        "PS012"
    ));
}

#[test]
fn ps012_detects_permutations_in_system_message_content() {
    let a = json!({"model":"gpt-4o","messages":[{"role":"system","content":"mcp://a\nmcp://b"},{"role":"user","content":"hi"}]});
    let mut b = a.clone();
    b["messages"][0]["content"] = json!("mcp://b\nmcp://a");
    let f = eval_pair(&OpenAiProvider, &a, &b, 1);
    assert!(has_code(&f, "PS012"));
    assert!(!has_code(&f, "PS004"));
}

#[test]
fn ps013_detects_rotating_openai_key_without_exposing_values() {
    let a = json!({"model":"gpt-4o","prompt_cache_key":"550e8400-e29b-41d4-a716-446655440000","messages":[{"role":"system","content":large_stable_system()}]});
    let mut b = a.clone();
    b["prompt_cache_key"] = json!("550e8400-e29b-41d4-a716-446655440001");
    let findings = eval_pair(&OpenAiProvider, &a, &b, 1);
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS013")
        .expect("rotating key");
    assert_eq!(f.json_path, "$.prompt_cache_key");
    assert!(f.estimated_wasted_tokens > 0);
    assert!(!f.explanation.contains("550e8400"));
    assert!(!has_code(&eval_pair(&OpenAiProvider, &a, &a, 1), "PS013"));
    b.as_object_mut().unwrap().remove("prompt_cache_key");
    assert!(!has_code(&eval_pair(&OpenAiProvider, &a, &b, 1), "PS013"));
}

#[test]
fn ps013_detects_rotating_self_hosted_salt() {
    let a = json!({"model":"local-model","cache_salt":"nonce-a","messages":[{"role":"system","content":large_stable_system()}]});
    let mut b = a.clone();
    b["cache_salt"] = json!("nonce-b");
    let vllm = VllmProvider::default();
    let f = eval_pair(&vllm, &a, &b, 1);
    assert_eq!(
        f.iter()
            .find(|f| f.rule_code == "PS013")
            .expect("salt")
            .json_path,
        "$.cache_salt"
    );
    assert!(!has_code(&eval_pair(&vllm, &a, &a, 1), "PS013"));
    assert!(!has_code(&eval_pair(&OpenAiProvider, &a, &b, 1), "PS013"));
}

#[test]
fn ps011_hardening_skips_unknown_placeholder_actual_cache_hit_and_names_models() {
    let req0 = json!({"model":"claude-sonnet-4-5","system":large_stable_system(),"messages":[{"role":"user","content":"hi"}]});
    let mut req1 = req0.clone();
    req1["model"] = json!("claude-haiku-4-5");
    let findings = eval_pair(&AnthropicProvider, &req0, &req1, 1);
    let f = findings
        .iter()
        .find(|f| f.rule_code == "PS011")
        .expect("PS011 finding");
    assert_finding_complete(f);
    assert_eq!(f.json_path, "$.model");
    assert!(f.explanation.contains("claude-sonnet-4-5"));
    assert!(f.explanation.contains("claude-haiku-4-5"));

    // Dirty model name containing an embedded secret token must be scrubbed in explanation.
    let mut dirty_req = req0.clone();
    dirty_req["model"] = json!("custom-model?api_key=sk-proj-secret1234567890");
    let dirty_findings = eval_pair(&AnthropicProvider, &req0, &dirty_req, 1);
    let dirty_f = dirty_findings
        .iter()
        .find(|f| f.rule_code == "PS011")
        .expect("dirty model PS011");
    assert!(!dirty_f.explanation.contains("sk-proj-secret1234567890"));
    assert!(dirty_f.explanation.contains("[REDACTED]"));

    // Missing/unknown model placeholder must not fire false PS011.
    let mut unknown_req = req0.clone();
    unknown_req["model"] = json!("unknown");
    assert!(!has_code(
        &eval_pair(&AnthropicProvider, &unknown_req, &req1, 1),
        "PS011"
    ));
    assert!(!has_code(
        &eval_pair(&AnthropicProvider, &req0, &unknown_req, 1),
        "PS011"
    ));

    // Proven actual cache hit on alias resolution suppresses warning.
    let t0 = build_normalized_turn(
        &AnthropicProvider,
        0,
        "alias-sess",
        ts(0),
        &req0,
        None,
        true,
    );
    let usage_hit = CacheUsage {
        total_input_tokens: 2000,
        cache_read_tokens: 1500,
        cache_write_tokens: 0,
        output_tokens: 20,
    };
    let mut t1 = build_normalized_turn(
        &AnthropicProvider,
        1,
        "alias-sess",
        ts(5),
        &req1,
        None,
        true,
    );
    t1.usage = Some(usage_hit);
    let align = AnthropicProvider.block_alignment(&t1.model);
    let pricing = PricingTable::builtin().lookup("anthropic", &t1.model);
    let diff = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
    let hit_findings = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: Some(&t0),
        curr_turn: &t1,
        diff: &diff,
        alignment: &align,
    });
    assert!(!has_code(&hit_findings, "PS011"));
}

#[test]
fn ps012_hardening_supports_gemini_parts_anthropic_blocks_crlf_uuid_list_and_hash_only() {
    // 1. Gemini systemInstruction.parts permutation
    let g0 = json!({
        "model": "gemini-2.5-flash",
        "systemInstruction": {"parts": [{"text": "Resources:\n- file_a.rs\n- file_b.rs"}]},
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}]
    });
    let mut g1 = g0.clone();
    g1["systemInstruction"]["parts"][0]["text"] = json!("Resources:\n- file_b.rs\n- file_a.rs");
    let gf = eval_pair(&GeminiProvider, &g0, &g1, 1);
    let ps12 = gf
        .iter()
        .find(|f| f.rule_code == "PS012")
        .expect("Gemini PS012");
    assert_finding_complete(ps12);
    assert_eq!(ps12.json_path, "$.systemInstruction.parts[0].text");
    assert!(ps12.estimated_wasted_tokens > 0);
    assert!(!has_code(&gf, "PS004"));

    // 2. Anthropic system block array + CRLF permutation
    let a0 = json!({
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": "alpha\r\nbeta"}],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let mut a1 = a0.clone();
    a1["system"][0]["text"] = json!("beta\r\nalpha");
    let af = eval_pair(&AnthropicProvider, &a0, &a1, 1);
    let af_ps12 = af
        .iter()
        .find(|f| f.rule_code == "PS012")
        .expect("Anthropic CRLF PS012");
    assert_eq!(af_ps12.json_path, "$.system[0].text");
    assert!(!has_code(&af, "PS004"));

    // Line-ending-only change in same order is NOT a permutation (remains PS004, not PS012).
    let mut crlf_only = a0.clone();
    crlf_only["system"][0]["text"] = json!("alpha\nbeta");
    assert!(!has_code(
        &eval_pair(&AnthropicProvider, &a0, &crlf_only, 1),
        "PS012"
    ));

    // 3. Permuted lines containing UUIDs fire PS012 only (no PS001 or PS004 double-fire).
    let u0 = json!({
        "model": "claude-sonnet-4-5",
        "system": "mcp://550e8400-e29b-41d4-a716-446655440000\nmcp://6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let mut u1 = u0.clone();
    u1["system"] = json!(
        "mcp://6ba7b810-9dad-11d1-80b4-00c04fd430c8\nmcp://550e8400-e29b-41d4-a716-446655440000"
    );
    let uf = eval_pair(&AnthropicProvider, &u0, &u1, 1);
    assert!(has_code(&uf, "PS012"), "{uf:?}");
    assert!(
        !has_code(&uf, "PS001"),
        "must not double-fire PS001: {uf:?}"
    );
    assert!(
        !has_code(&uf, "PS004"),
        "must not double-fire PS004: {uf:?}"
    );

    // 4. Hash-only mode (Value::Null) never panics or false-fires PS012.
    let mut h0 = build_normalized_turn(&AnthropicProvider, 0, "h", ts(0), &a0, None, false);
    let mut h1 = build_normalized_turn(&AnthropicProvider, 1, "h", ts(1), &a1, None, false);
    for seg in &mut h0.segments {
        seg.value = Value::Null;
        seg.canonical_bytes.clear();
    }
    for seg in &mut h1.segments {
        seg.value = Value::Null;
        seg.canonical_bytes.clear();
    }
    let align = AnthropicProvider.block_alignment(&h1.model);
    let pricing = PricingTable::builtin().lookup("anthropic", &h1.model);
    let diff = PrefixDiffEngine::compare_turns(Some(&h0), &h1, &align, &pricing);
    let hf = RuleRegistry::default_registry().evaluate(&TurnDiffContext {
        prev_turn: Some(&h0),
        curr_turn: &h1,
        diff: &diff,
        alignment: &align,
    });
    assert!(!has_code(&hf, "PS012"));
}

#[test]
fn ps013_hardening_handles_hash_only_whitespace_and_model_switch() {
    let a = json!({
        "model": "gpt-4o",
        "prompt_cache_key": "   ",
        "messages": [{"role": "system", "content": large_stable_system()}]
    });
    let mut b = a.clone();
    b["prompt_cache_key"] = json!("stable-key");
    assert!(!has_code(&eval_pair(&OpenAiProvider, &a, &b, 1), "PS013"));

    // Hash-only (`include_raw_request = false`) safely returns no PS013.
    let mut r0 = a.clone();
    r0["prompt_cache_key"] = json!("key-1");
    let mut r1 = a.clone();
    r1["prompt_cache_key"] = json!("key-2");
    let t0 = build_normalized_turn(&OpenAiProvider, 0, "hash-only", ts(0), &r0, None, false);
    let t1 = build_normalized_turn(&OpenAiProvider, 1, "hash-only", ts(1), &r1, None, false);
    let align = OpenAiProvider.block_alignment(&t1.model);
    let pricing = PricingTable::builtin().lookup("openai", &t1.model);
    let diff = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
    assert!(!has_code(
        &RuleRegistry::default_registry().evaluate(&TurnDiffContext {
            prev_turn: Some(&t0),
            curr_turn: &t1,
            diff: &diff,
            alignment: &align,
        }),
        "PS013"
    ));

    // Trailing whitespace difference on identical model still fires PS013 (trimmed parity with PS011).
    let mut ws_m1 = r1.clone();
    ws_m1["model"] = json!("gpt-4o ");
    let wsf = eval_pair(&OpenAiProvider, &r0, &ws_m1, 1);
    assert!(has_code(&wsf, "PS013"));
    assert!(!has_code(&wsf, "PS011"));

    // When model also changes, PS011 reports the model switch and PS013 stays suppressed.
    let mut m1 = r1.clone();
    m1["model"] = json!("gpt-4o-mini");
    let mf = eval_pair(&OpenAiProvider, &r0, &m1, 1);
    assert!(has_code(&mf, "PS011"));
    assert!(!has_code(&mf, "PS013"));
}
