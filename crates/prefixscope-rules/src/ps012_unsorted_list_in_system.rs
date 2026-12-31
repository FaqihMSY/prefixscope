use crate::{CacheRule, TurnDiffContext, effective_wasted_tokens};
use prefixscope_core::{RuleFinding, SegmentKind, Severity};

/// `PS012`: The same system list serialized in a different order.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps012UnsortedListInSystem;

impl CacheRule for Ps012UnsortedListInSystem {
    fn code(&self) -> &'static str {
        "PS012"
    }
    fn name(&self) -> &'static str {
        "unsorted-system-list"
    }
    fn severity(&self) -> Severity {
        Severity::Warning
    }
    fn description(&self) -> &'static str {
        "A system resource or file list changes order between turns"
    }
    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let div = ctx.diff.divergence.as_ref()?;
        if div.segment_kind != SegmentKind::System {
            return None;
        }
        let p = system_lines(&prev.segment(SegmentKind::System)?.value);
        let c = system_lines(&ctx.curr_turn.segment(SegmentKind::System)?.value);
        if p.len() < 2 || p == c {
            return None;
        }
        let mut ps = p.clone();
        let mut cs = c.clone();
        ps.sort_unstable();
        cs.sort_unstable();
        if ps != cs {
            return None;
        }
        Some(RuleFinding{rule_code:self.code().into(),rule_name:self.name().into(),severity:self.severity(),json_path:div.json_path.clone(),explanation:"The system prompt contains the same newline-delimited items in a different order, so serialization is non-deterministic.".into(),remediation:"Sort MCP resources, open files, and git-status entries by a stable key before inserting them into the system prompt.".into(),estimated_wasted_tokens:effective_wasted_tokens(ctx)})
    }
}

fn system_lines(value: &serde_json::Value) -> Vec<String> {
    let text = match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => {
            items.iter().map(system_text).collect::<Vec<_>>().join("\n")
        }
        other => system_text(other),
    };
    text.lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn system_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Object(map) => map
            .get("text")
            .or_else(|| map.get("content"))
            .map(system_text)
            .unwrap_or_else(|| value.to_string()),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use prefixscope_core::{
        BlockAlignment, CostEstimate, DivergencePoint, NormalizedTurn, PrefixSegment, TurnReport,
    };
    use serde_json::json;
    fn t(s: &str) -> NormalizedTurn {
        NormalizedTurn {
            turn_index: 0,
            session_id: "s".into(),
            provider: "openai".into(),
            model: "gpt".into(),
            timestamp: Utc::now(),
            segments: vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!(s),
            )],
            cache_breakpoints: vec![],
            ttl_seconds: None,
            usage: None,
            raw_request: None,
            partial_prefix: false,
            source_file: None,
            source_line: None,
        }
    }
    #[test]
    fn catches_permutation() {
        let p = t("alpha\nbeta\ngamma");
        let c = t("gamma\nalpha\nbeta");
        let d = TurnReport {
            turn_index: 1,
            timestamp: Utc::now(),
            elapsed_since_prev_seconds: None,
            ttl_expired: false,
            prev_total_tokens: 20,
            curr_total_tokens: 20,
            prev_cacheable_tokens: 0,
            matched_prefix_tokens: 1,
            survived_cached_tokens: 0,
            busted_tokens: 19,
            potential_hit_rate: 0.0,
            expected_hit_rate: 0.0,
            actual_hit_rate: None,
            divergence: Some(DivergencePoint {
                byte_offset: 0,
                token_offset: 0,
                json_path: "$.system".into(),
                segment_kind: SegmentKind::System,
                before_snippet: "".into(),
                after_snippet: "".into(),
            }),
            cost: CostEstimate::default(),
            usage: None,
            findings: vec![],
            source_file: None,
            source_line: None,
        };
        let a = BlockAlignment {
            min_cacheable_tokens: 1,
            block_step_tokens: 1,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        };
        let x = TurnDiffContext {
            prev_turn: Some(&p),
            curr_turn: &c,
            diff: &d,
            alignment: &a,
        };
        assert_eq!(
            Ps012UnsortedListInSystem.check(&x).unwrap().rule_code,
            "PS012"
        );
    }
}
