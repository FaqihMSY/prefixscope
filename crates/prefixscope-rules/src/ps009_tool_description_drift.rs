use prefixscope_core::{RuleFinding, SegmentKind, Severity};
use serde_json::Value;

use crate::{CacheRule, TurnDiffContext, effective_wasted_tokens};

/// `PS009`: A stable tool identity whose description changes only in embedded dynamic values.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps009ToolDescriptionDrift;

impl CacheRule for Ps009ToolDescriptionDrift {
    fn code(&self) -> &'static str {
        "PS009"
    }
    fn name(&self) -> &'static str {
        "tool-description-drift"
    }
    fn severity(&self) -> Severity {
        Severity::Warning
    }
    fn description(&self) -> &'static str {
        "A tool description contains changing runtime data and invalidates the tool prefix"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let div = ctx.diff.divergence.as_ref()?;
        if div.segment_kind != SegmentKind::Tools {
            return None;
        }
        let old = prev.segment(SegmentKind::Tools)?.value.as_array()?;
        let new = ctx
            .curr_turn
            .segment(SegmentKind::Tools)?
            .value
            .as_array()?;
        let mut changed = None;
        for old_tool in old {
            let name = tool_name(old_tool)?;
            let new_tool = new
                .iter()
                .find(|tool| tool_name(tool).as_deref() == Some(name.as_str()))?;
            let old_desc = tool_description(old_tool)?;
            let new_desc = tool_description(new_tool)?;
            if old_desc != new_desc && mask_dynamic(&old_desc) == mask_dynamic(&new_desc) {
                changed = Some((name, old_desc, new_desc));
                break;
            }
        }
        let (name, old_desc, new_desc) = changed?;
        Some(RuleFinding {
            rule_code: self.code().to_string(),
            rule_name: self.name().to_string(),
            severity: self.severity(),
            json_path: format!("{}.{}[description]", div.json_path, name),
            explanation: format!("Tool `{name}` changed only an embedded dynamic value in its description: `{old_desc}` -> `{new_desc}`."),
            remediation: "Keep tool descriptions static; move counts, status, timestamps, and other runtime values into tool arguments or messages.".to_string(),
            estimated_wasted_tokens: effective_wasted_tokens(ctx),
        })
    }
}

fn tool_name(value: &Value) -> Option<String> {
    value
        .get("function")
        .and_then(|v| v.get("name"))
        .or_else(|| value.get("name"))?
        .as_str()
        .map(ToOwned::to_owned)
}

fn tool_description(value: &Value) -> Option<String> {
    value
        .get("function")
        .and_then(|v| v.get("description"))
        .or_else(|| value.get("description"))?
        .as_str()
        .map(ToOwned::to_owned)
}

fn mask_dynamic(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut in_digits = false;
    for ch in value.chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                out.push('#');
                in_digits = true;
            }
        } else {
            in_digits = false;
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use prefixscope_core::{
        BlockAlignment, CostEstimate, DivergencePoint, NormalizedTurn, PrefixSegment, SegmentKind,
        TurnReport,
    };
    use serde_json::json;

    fn turn(tools: Value) -> NormalizedTurn {
        NormalizedTurn {
            turn_index: 1,
            session_id: "s".into(),
            provider: "openai".into(),
            model: "gpt".into(),
            timestamp: Utc::now(),
            segments: vec![PrefixSegment::from_value(
                SegmentKind::Tools,
                "$.tools",
                tools,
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
    fn catches_dynamic_description() {
        let prev = turn(json!([{ "function": {"name":"search", "description":"Search 42 files"}}]));
        let curr = turn(json!([{ "function": {"name":"search", "description":"Search 43 files"}}]));
        let diff = TurnReport {
            turn_index: 1,
            timestamp: Utc::now(),
            elapsed_since_prev_seconds: None,
            ttl_expired: false,
            prev_total_tokens: 10,
            curr_total_tokens: 10,
            prev_cacheable_tokens: 0,
            matched_prefix_tokens: 1,
            survived_cached_tokens: 0,
            busted_tokens: 9,
            potential_hit_rate: 0.0,
            expected_hit_rate: 0.0,
            actual_hit_rate: None,
            divergence: Some(DivergencePoint {
                byte_offset: 1,
                token_offset: 1,
                json_path: "$.tools[0]".into(),
                segment_kind: SegmentKind::Tools,
                before_snippet: "".into(),
                after_snippet: "".into(),
            }),
            cost: CostEstimate::default(),
            usage: None,
            findings: vec![],
            source_file: None,
            source_line: None,
        };
        let ctx = TurnDiffContext {
            prev_turn: Some(&prev),
            curr_turn: &curr,
            diff: &diff,
            alignment: &BlockAlignment {
                min_cacheable_tokens: 1,
                block_step_tokens: 1,
                max_breakpoints: None,
                uses_explicit_breakpoints: false,
            },
        };
        assert_eq!(
            Ps009ToolDescriptionDrift.check(&ctx).unwrap().rule_code,
            "PS009"
        );
    }
}
