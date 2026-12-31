use crate::{CacheRule, TurnDiffContext, effective_wasted_tokens};
use prefixscope_core::{RuleFinding, Severity};

/// `PS010`: Anthropic prefixes large enough to cache but missing explicit cache_control.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps010MissingCacheControl;

impl CacheRule for Ps010MissingCacheControl {
    fn code(&self) -> &'static str {
        "PS010"
    }
    fn name(&self) -> &'static str {
        "missing-anthropic-cache-control"
    }
    fn severity(&self) -> Severity {
        Severity::Warning
    }
    fn description(&self) -> &'static str {
        "A large stable Anthropic prefix has no explicit cache_control breakpoint"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        if ctx.curr_turn.provider != "anthropic"
            || ctx.curr_turn.partial_prefix
            || prev.session_id != ctx.curr_turn.session_id
        {
            return None;
        }
        if ctx.diff.divergence.is_some()
            || ctx.diff.matched_prefix_tokens < ctx.alignment.min_cacheable_tokens
        {
            return None;
        }
        if !ctx.curr_turn.cache_breakpoints.is_empty()
            || ctx.curr_turn.total_tokens() < ctx.alignment.min_cacheable_tokens
        {
            return None;
        }
        Some(RuleFinding {
            rule_code: self.code().to_string(), rule_name: self.name().to_string(), severity: self.severity(),
            json_path: "$.system".into(),
            explanation: format!("Anthropic has a stable prefix of {} tokens across consecutive turns, but no explicit cache_control breakpoint.", ctx.curr_turn.total_tokens()),
            remediation: "Add an Anthropic cache_control breakpoint at the end of the stable system/tools prefix, respecting the model minimum cacheable-token threshold.".into(),
            estimated_wasted_tokens: effective_wasted_tokens(ctx),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use prefixscope_core::{
        BlockAlignment, CostEstimate, NormalizedTurn, PrefixSegment, SegmentKind, TurnReport,
    };
    use serde_json::json;
    fn turn(provider: &str) -> NormalizedTurn {
        NormalizedTurn {
            turn_index: 1,
            session_id: "s".into(),
            provider: provider.into(),
            model: "claude-sonnet".into(),
            timestamp: Utc::now(),
            segments: vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!("stable"),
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
    fn warns_for_large_stable_anthropic_prefix() {
        let large = "stable ".repeat(2000);
        let p = NormalizedTurn {
            segments: vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                serde_json::json!(large.clone()),
            )],
            ..turn("anthropic")
        };
        let c = NormalizedTurn {
            segments: vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                serde_json::json!(large),
            )],
            ..turn("anthropic")
        };
        let d = TurnReport {
            turn_index: 1,
            timestamp: Utc::now(),
            elapsed_since_prev_seconds: None,
            ttl_expired: false,
            prev_total_tokens: 2000,
            curr_total_tokens: 2000,
            prev_cacheable_tokens: 2000,
            matched_prefix_tokens: 2000,
            survived_cached_tokens: 0,
            busted_tokens: 0,
            potential_hit_rate: 0.0,
            expected_hit_rate: 0.0,
            actual_hit_rate: None,
            divergence: None,
            cost: CostEstimate::default(),
            usage: None,
            findings: vec![],
            source_file: None,
            source_line: None,
        };
        let a = BlockAlignment {
            min_cacheable_tokens: 1024,
            block_step_tokens: 1,
            max_breakpoints: Some(4),
            uses_explicit_breakpoints: true,
        };
        let ctx = TurnDiffContext {
            prev_turn: Some(&p),
            curr_turn: &c,
            diff: &d,
            alignment: &a,
        };
        assert!(Ps010MissingCacheControl.check(&ctx).is_some());
    }
}
