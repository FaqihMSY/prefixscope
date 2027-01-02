use prefixscope_core::{RuleFinding, SegmentKind, Severity};

use crate::{CacheRule, TurnDiffContext, effective_wasted_tokens, is_volatile_only_change};

/// `PS004`: Dynamic context (RAG, memory, editor/file status) prepended or injected into `system`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps004DynamicPrepend;

impl CacheRule for Ps004DynamicPrepend {
    fn code(&self) -> &'static str {
        "PS004"
    }

    fn name(&self) -> &'static str {
        "dynamic-context-prepended-to-system"
    }

    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn description(&self) -> &'static str {
        "Dynamic context was prepended or mutated inside the system prompt instead of appended to messages"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let div = ctx.diff.divergence.as_ref()?;
        if div.segment_kind != SegmentKind::System {
            return None;
        }

        let prev_sys = prev.segment(SegmentKind::System);
        let curr_sys = ctx.curr_turn.segment(SegmentKind::System);

        if let (Some(p), Some(c)) = (prev_sys, curr_sys)
            && is_volatile_only_change(&p.canonical_bytes, &c.canonical_bytes)
        {
            // Pure timestamp/UUID flip is reported solely by PS001.
            return None;
        }

        if let (Some(p), Some(c)) = (prev_sys, curr_sys)
            && crate::ps012_unsorted_list_in_system::is_line_permutation(&p.value, &c.value)
        {
            return None;
        }

        let mutation_kind = match (prev_sys, curr_sys) {
            (Some(p), Some(c)) => {
                let p_text = extract_system_text(&p.value);
                let c_text = extract_system_text(&c.value);
                if !p_text.is_empty() && c_text.ends_with(&p_text) && c_text.len() > p_text.len() {
                    "Dynamic context was prepended before the existing system prompt"
                } else if !p_text.is_empty()
                    && c_text.starts_with(&p_text)
                    && c_text.len() > p_text.len()
                {
                    "Dynamic context was appended inside the system prompt, shifting downstream messages"
                } else {
                    "System prompt content mutated mid-session with dynamic state"
                }
            }
            (None, Some(_)) => "A system segment was injected mid-session before existing messages",
            (Some(_), None) => "The system segment was removed mid-session",
            (None, None) => return None,
        };

        let wasted = effective_wasted_tokens(ctx);

        Some(RuleFinding {
            rule_code: self.code().to_string(),
            rule_name: self.name().to_string(),
            severity: self.severity(),
            json_path: div.json_path.clone(),
            explanation: format!(
                "{mutation_kind} at `{}` (token {}), invalidating all subsequent KV-cache blocks.",
                div.json_path, div.token_offset
            ),
            remediation: "Keep the system prompt strictly immutable across turns. Inject RAG chunks, memory retrieval results, and live workspace state as appended user/tool messages at the tail of `messages`.".to_string(),
            estimated_wasted_tokens: wasted,
        })
    }
}

fn extract_system_text(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Object(map) => map
            .get("content")
            .or_else(|| map.get("text"))
            .map(extract_system_text)
            .unwrap_or_else(|| val.to_string()),
        serde_json::Value::Array(items) => items
            .iter()
            .map(extract_system_text)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => val.to_string(),
    }
}
