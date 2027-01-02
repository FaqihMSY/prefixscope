use crate::{CacheRule, TurnDiffContext};
use prefixscope_core::{RuleFinding, Severity};

/// `PS013`: Cache routing key or salt rotates across consecutive requests.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps013VolatileCacheKey;

impl CacheRule for Ps013VolatileCacheKey {
    fn code(&self) -> &'static str {
        "PS013"
    }

    fn name(&self) -> &'static str {
        "volatile-cache-routing-key"
    }

    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn description(&self) -> &'static str {
        "Cache routing key or salt rotates across consecutive requests"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let curr = ctx.curr_turn;
        if prev.session_id != curr.session_id
            || prev.provider != curr.provider
            || prev.model.trim() != curr.model.trim()
        {
            return None;
        }
        let field = match curr.provider.as_str() {
            "openai" => "prompt_cache_key",
            "vllm" | "sglang" => "cache_salt",
            _ => return None,
        };
        let old = prev.raw_request.as_ref()?.get(field)?.as_str()?;
        let new = curr.raw_request.as_ref()?.get(field)?.as_str()?;
        if old.trim().is_empty() || new.trim().is_empty() || old == new {
            return None;
        }
        Some(RuleFinding {
            rule_code: self.code().into(),
            rule_name: self.name().into(),
            severity: self.severity(),
            json_path: format!("$.{field}"),
            explanation: format!(
                "The {field} changed between consecutive requests; a rotating request identifier or salt can prevent reuse of an otherwise stable prefix."
            ),
            remediation: "Use a stable session or routing key rather than a per-request nonce. Preserve any intentional tenant isolation.".into(),
            estimated_wasted_tokens: ctx.diff.matched_prefix_tokens,
        })
    }
}
