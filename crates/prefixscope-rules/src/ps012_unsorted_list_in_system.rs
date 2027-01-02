use crate::{CacheRule, TurnDiffContext};
use prefixscope_core::{RuleFinding, Severity};

/// `PS012`: Identical system prompt lines are serialized in a different order.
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
        Severity::Error
    }

    fn description(&self) -> &'static str {
        "Identical system prompt lines are serialized in a different order"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let div = ctx.diff.divergence.as_ref()?;
        if div.segment_kind != prefixscope_core::SegmentKind::System {
            return None;
        }
        let before = prev.segment(prefixscope_core::SegmentKind::System)?;
        let after = ctx
            .curr_turn
            .segment(prefixscope_core::SegmentKind::System)?;
        if !is_line_permutation(&before.value, &after.value) {
            return None;
        }
        Some(RuleFinding {
            rule_code: self.code().into(),
            rule_name: self.name().into(),
            severity: self.severity(),
            json_path: div.json_path.clone(),
            explanation: "System prompt lines contain identical items in a different order, shifting the cache prefix.".into(),
            remediation: "Sort unordered resource and file listings deterministically before serializing the system prompt.".into(),
            estimated_wasted_tokens: crate::effective_wasted_tokens(ctx),
        })
    }
}

// Compare only text permutations inside otherwise unchanged system structures.
// Sorting borrowed lines preserves multiplicity, so additions and removals cannot match.
pub(crate) fn is_line_permutation(before: &serde_json::Value, after: &serde_json::Value) -> bool {
    use serde_json::Value;
    if before == after {
        return false;
    }
    match (before, after) {
        (Value::String(a), Value::String(b)) => {
            // Keep whitespace and duplicate items significant; do not conflate trailing newlines.
            if a.ends_with('\n') != b.ends_with('\n') {
                return false;
            }
            let mut left: Vec<_> = a
                .split('\n')
                .map(|line| line.strip_suffix('\r').unwrap_or(line))
                .collect();
            let mut right: Vec<_> = b
                .split('\n')
                .map(|line| line.strip_suffix('\r').unwrap_or(line))
                .collect();
            if left.len() < 2 || left.len() != right.len() || left == right {
                return false;
            }
            left.sort_unstable();
            right.sort_unstable();
            left == right
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .all(|(x, y)| x == y || is_line_permutation(x, y)),
        (Value::Object(a), Value::Object(b)) if a.len() == b.len() => {
            a.iter().zip(b).all(|((k, x), (l, y))| {
                k == l
                    && (x == y
                        || (matches!(k.as_str(), "text" | "content" | "parts")
                            && is_line_permutation(x, y)))
            })
        }
        _ => false,
    }
}
