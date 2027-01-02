use std::fmt::Write as _;

use prefixscope_core::{SessionReport, Severity};
use prefixscope_rules::RuleRegistry;
use serde_json::{Value, json};

use crate::{RenderOptions, normalize_trace_path_str, sanitize_options, sanitize_report_secrets};

/// Renders a valid SARIF 2.1.0 JSON report ready for GitHub Code Scanning ingestion,
/// with RFC-3986-valid relative forward-slash percent-encoded artifact URIs and secret scrubbing.
#[must_use]
pub fn render_sarif(report: &SessionReport, options: &RenderOptions) -> String {
    let clean_report = sanitize_report_secrets(report);
    let clean_opts = sanitize_options(options);
    let report = &clean_report;

    let default_uri = to_sarif_relative_uri(
        clean_opts
            .trace_path
            .as_deref()
            .unwrap_or(&format!("{}.jsonl", report.session_id)),
    );

    let registry = RuleRegistry::default_registry();
    let mut rules_meta: Vec<Value> = Vec::new();
    for code in registry.codes() {
        let (name, desc, level) = rule_catalog_metadata(code);
        rules_meta.push(json!({
            "id": code,
            "name": name,
            "shortDescription": { "text": desc },
            "helpUri": format!("https://github.com/FaqihMSY/prefixscope#{}", code.to_ascii_lowercase()),
            "defaultConfiguration": { "level": level }
        }));
    }

    let mut results: Vec<Value> = Vec::new();
    for turn in &report.turns {
        let start_line = turn
            .source_line
            .unwrap_or_else(|| turn.turn_index.saturating_add(1))
            .max(1);
        let turn_uri = turn
            .source_file
            .as_deref()
            .map(to_sarif_relative_uri)
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| default_uri.clone());

        for finding in &turn.findings {
            let level = match finding.severity {
                Severity::Error => "error",
                Severity::Warning => "warning",
                Severity::Info => "note",
            };
            let mut props = json!({
                "sessionId": report.session_id,
                "provider": report.provider,
                "model": report.model,
                "turnIndex": turn.turn_index,
                "jsonPath": finding.json_path,
                "estimatedWastedTokens": finding.estimated_wasted_tokens,
                "turnWastedUsd": turn.cost.wasted_usd,
                "remediation": finding.remediation,
            });
            if let Some(div) = &turn.divergence
                && let Some(map) = props.as_object_mut()
            {
                map.insert("byteOffset".to_string(), json!(div.byte_offset));
                map.insert("tokenOffset".to_string(), json!(div.token_offset));
                map.insert("beforeSnippet".to_string(), json!(div.before_snippet));
                map.insert("afterSnippet".to_string(), json!(div.after_snippet));
            }

            results.push(json!({
                "ruleId": finding.rule_code,
                "level": level,
                "message": {
                    "text": format!(
                        "{} Remediation: {}",
                        finding.explanation, finding.remediation
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {
                                "uri": turn_uri
                            },
                            "region": {
                                "startLine": start_line
                            }
                        },
                        "logicalLocations": [
                            {
                                "name": finding.json_path,
                                "fullyQualifiedName": format!("turn[{}]:{}", turn.turn_index, finding.json_path),
                                "kind": "json_path"
                            }
                        ]
                    }
                ],
                "properties": props
            }));
        }
    }

    let sarif = json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "prefixscope",
                        "version": env!("CARGO_PKG_VERSION"),
                        "informationUri": "https://github.com/FaqihMSY/prefixscope",
                        "rules": rules_meta
                    }
                },
                "results": results
            }
        ]
    });

    serde_json::to_string_pretty(&sarif).unwrap_or_else(|_| "{}".to_string())
}

/// Converts a filesystem path into an RFC-3986-valid relative forward-slash URI (percent-encoding
/// reserved characters and never emitting raw Windows drive paths like `D:/...`).
fn to_sarif_relative_uri(raw: &str) -> String {
    let normalized = normalize_trace_path_str(raw);
    let mut encoded = String::with_capacity(normalized.len());
    for &b in normalized.as_bytes() {
        let is_unreserved =
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/');
        if is_unreserved {
            encoded.push(b as char);
        } else {
            let _ = write!(encoded, "%{b:02X}");
        }
    }
    encoded
}

fn rule_catalog_metadata(code: &str) -> (&'static str, &'static str, &'static str) {
    match code {
        "PS001" => (
            "VolatileTimestampInPrefix",
            "Volatile timestamp, date, epoch, or UUID mutated inside the prompt prefix",
            "error",
        ),
        "PS002" => (
            "NonDeterministicToolOrdering",
            "Non-deterministic JSON key order or tool array permutation inside tool definitions",
            "error",
        ),
        "PS003" => (
            "MidSessionToolShift",
            "Tools were added, removed, or renamed mid-session, shifting the tool prefix",
            "error",
        ),
        "PS004" => (
            "DynamicContextPrependedToSystem",
            "Dynamic context (RAG/memory/state) was inserted or modified inside the system prompt",
            "error",
        ),
        "PS005" => (
            "HistoricalMessageMutation",
            "An earlier historical message or tool_result was mutated in place instead of appending",
            "error",
        ),
        "PS006" => (
            "CacheTtlExpiry",
            "Idle gap between turns exceeded the provider KV-cache TTL window",
            "warning",
        ),
        "PS007" => (
            "CacheBreakpointMisaligned",
            "Cache breakpoint placed below minimum model token threshold or exceeds breakpoint cap",
            "warning",
        ),
        "PS008" => (
            "DestructiveHistoryCompaction",
            "Conversation history was destructively truncated, evicted, or overwritten at the head",
            "error",
        ),
        "PS011" => (
            "ModelSwitch",
            "Consecutive turns switch models within the same session",
            "warning",
        ),
        "PS012" => (
            "UnsortedListInSystem",
            "Identical system prompt lines are serialized in a different order",
            "error",
        ),
        "PS013" => (
            "VolatileCacheKey",
            "Cache routing key or salt rotates across consecutive requests",
            "error",
        ),
        _ => (
            "PrefixCacheRule",
            "Prompt KV-cache stability rule violation",
            "warning",
        ),
    }
}
