use crate::{CacheRule, TurnDiffContext};
use prefixscope_core::{RuleFinding, Severity};

/// `PS011`: Consecutive turns switch models within the same session.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps011ModelSwitch;

impl CacheRule for Ps011ModelSwitch {
    fn code(&self) -> &'static str {
        "PS011"
    }
    fn name(&self) -> &'static str {
        "mid-session-model-switch"
    }
    fn severity(&self) -> Severity {
        Severity::Warning
    }
    fn description(&self) -> &'static str {
        "Consecutive turns switch models within the same session"
    }
    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let curr = ctx.curr_turn;
        if prev.session_id != curr.session_id
            || prev.model.is_empty()
            || curr.model.is_empty()
            || prev.model == curr.model
        {
            return None;
        }
        Some(RuleFinding {
            rule_code: self.code().into(), rule_name: self.name().into(), severity: self.severity(),
            json_path: "$.model".into(),
            explanation: "The model changed between consecutive turns, so the preceding model's KV-cache cannot be assumed reusable.".into(),
            remediation: "Keep the model fixed for a session, or start separate sessions for distinct models.".into(),
            estimated_wasted_tokens: ctx.diff.matched_prefix_tokens,
        })
    }
}
