use crate::{CacheRule, TurnDiffContext};
use prefixscope_core::{RuleFinding, Severity, scrub_secrets_in_text};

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
        let prev_model = prev.model.trim();
        let curr_model = curr.model.trim();
        if prev.session_id != curr.session_id
            || prev_model.is_empty()
            || curr_model.is_empty()
            || prev_model.eq_ignore_ascii_case("unknown")
            || curr_model.eq_ignore_ascii_case("unknown")
            || prev_model == curr_model
            || curr.usage.is_some_and(|u| u.cache_read_tokens > 0)
        {
            return None;
        }
        let from_model = scrub_secrets_in_text(prev_model);
        let to_model = scrub_secrets_in_text(curr_model);
        Some(RuleFinding {
            rule_code: self.code().into(),
            rule_name: self.name().into(),
            severity: self.severity(),
            json_path: "$.model".into(),
            explanation: format!(
                "The model switched from `{from_model}` to `{to_model}` between consecutive turns, so the preceding model's KV-cache cannot be assumed reusable."
            ),
            remediation: "Keep the model fixed for a session, or start separate sessions for distinct models.".into(),
            estimated_wasted_tokens: ctx.diff.matched_prefix_tokens,
        })
    }
}
