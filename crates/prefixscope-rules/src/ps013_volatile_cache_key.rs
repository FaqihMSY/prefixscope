use crate::{CacheRule, TurnDiffContext};
use prefixscope_core::{RuleFinding, Severity};

/// `PS013`: Per-request routing keys defeat cache affinity.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps013VolatileCacheKey;

impl CacheRule for Ps013VolatileCacheKey {
    fn code(&self) -> &'static str {
        "PS013"
    }
    fn name(&self) -> &'static str {
        "volatile-cache-key"
    }
    fn severity(&self) -> Severity {
        Severity::Error
    }
    fn description(&self) -> &'static str {
        "A prompt cache routing key changes on every request"
    }
    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        if prev.session_id != ctx.curr_turn.session_id {
            return None;
        }
        let (key, provider) = match ctx.curr_turn.provider.as_str() {
            "openai" => ("prompt_cache_key", "OpenAI"),
            "vllm" | "sglang" => ("cache_salt", "vLLM/SGLang"),
            _ => return None,
        };
        let old = prev.raw_request.as_ref()?.get(key)?.as_str()?;
        let new = ctx.curr_turn.raw_request.as_ref()?.get(key)?.as_str()?;
        if old.is_empty() || new.is_empty() || old == new {
            return None;
        }
        Some(RuleFinding {
            rule_code: self.code().into(),
            rule_name: self.name().into(),
            severity: self.severity(),
            json_path: format!("$.raw_request.{key}"),
            explanation: format!(
                "{provider} routing key changed from `{old}` to `{new}` between consecutive turns, defeating prefix-cache affinity."
            ),
            remediation: format!(
                "Derive `{key}` from stable session or prompt identity; do not append a UUID, nonce, or request timestamp."
            ),
            estimated_wasted_tokens: prev.total_tokens(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use prefixscope_core::{BlockAlignment, CostEstimate, NormalizedTurn, TurnReport};
    use serde_json::json;
    fn t(k: &str) -> NormalizedTurn {
        NormalizedTurn {
            turn_index: 0,
            session_id: "s".into(),
            provider: "openai".into(),
            model: "gpt".into(),
            timestamp: Utc::now(),
            segments: vec![],
            cache_breakpoints: vec![],
            ttl_seconds: None,
            usage: None,
            raw_request: Some(json!({"prompt_cache_key":k})),
            partial_prefix: false,
            source_file: None,
            source_line: None,
        }
    }
    #[test]
    fn catches_rotating_key() {
        let p = t("req-a");
        let c = t("req-b");
        let d = TurnReport {
            turn_index: 1,
            timestamp: Utc::now(),
            elapsed_since_prev_seconds: None,
            ttl_expired: false,
            prev_total_tokens: 100,
            curr_total_tokens: 100,
            prev_cacheable_tokens: 0,
            matched_prefix_tokens: 0,
            survived_cached_tokens: 0,
            busted_tokens: 100,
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
        assert_eq!(Ps013VolatileCacheKey.check(&x).unwrap().rule_code, "PS013");
    }
}
