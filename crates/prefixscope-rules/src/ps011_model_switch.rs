use crate::{CacheRule, TurnDiffContext};
use prefixscope_core::{RuleFinding, Severity};

/// `PS011`: Switching models partitions provider KV-cache namespaces.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps011ModelSwitch;

impl CacheRule for Ps011ModelSwitch {
    fn code(&self) -> &'static str {
        "PS011"
    }
    fn name(&self) -> &'static str {
        "mixed-model-session"
    }
    fn severity(&self) -> Severity {
        Severity::Warning
    }
    fn description(&self) -> &'static str {
        "Consecutive turns in one session switch models and lose cache affinity"
    }
    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        if prev.session_id != ctx.curr_turn.session_id
            || prev.model.is_empty()
            || ctx.curr_turn.model.is_empty()
            || prev.model == ctx.curr_turn.model
        {
            return None;
        }
        Some(RuleFinding { rule_code:self.code().into(), rule_name:self.name().into(), severity:self.severity(), json_path:"$.model".into(), explanation:format!("The session switched models from `{}` to `{}`; each model uses a separate KV-cache namespace.", prev.model, ctx.curr_turn.model), remediation:"Keep a session on one model family, or start a new session when deliberately changing models.".into(), estimated_wasted_tokens:prev.total_tokens() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use prefixscope_core::{BlockAlignment, CostEstimate, NormalizedTurn, TurnReport};
    fn t(m: &str) -> NormalizedTurn {
        NormalizedTurn {
            turn_index: 0,
            session_id: "s".into(),
            provider: "anthropic".into(),
            model: m.into(),
            timestamp: Utc::now(),
            segments: vec![],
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
    fn catches_switch() {
        let p = t("claude-sonnet");
        let c = t("claude-haiku");
        let d = TurnReport {
            turn_index: 1,
            timestamp: Utc::now(),
            elapsed_since_prev_seconds: None,
            ttl_expired: false,
            prev_total_tokens: 1234,
            curr_total_tokens: 100,
            prev_cacheable_tokens: 0,
            matched_prefix_tokens: 0,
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
        assert_eq!(Ps011ModelSwitch.check(&x).unwrap().rule_code, "PS011");
    }
}
