use prefixscope_core::{RuleFinding, SegmentKind, Severity};

use crate::{CacheRule, TurnDiffContext, effective_wasted_tokens, find_volatile_matches};

/// `PS001`: Volatile timestamp, date, or UUID inside the prompt prefix.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ps001VolatileTimestamp;

impl CacheRule for Ps001VolatileTimestamp {
    fn code(&self) -> &'static str {
        "PS001"
    }

    fn name(&self) -> &'static str {
        "volatile-timestamp-in-prefix"
    }

    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn description(&self) -> &'static str {
        "Volatile timestamp, date, epoch, or UUID mutated inside the prompt prefix"
    }

    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding> {
        let prev = ctx.prev_turn?;
        let div = ctx.diff.divergence.as_ref()?;

        if div.segment_kind == SegmentKind::System
            && let (Some(p), Some(c)) = (
                prev.segment(SegmentKind::System),
                ctx.curr_turn.segment(SegmentKind::System),
            )
            && crate::ps012_unsorted_list_in_system::is_line_permutation(&p.value, &c.value)
        {
            // Pure line permutation of static system items (even containing UUIDs/dates) belongs solely to PS012.
            return None;
        }

        let diff_pos = first_diff_byte(&div.before_snippet, &div.after_snippet);
        let before_matches = find_volatile_matches(&div.before_snippet);
        let after_matches = find_volatile_matches(&div.after_snippet);

        // Locate the first mismatched volatile token pair right at the actual divergence position,
        // so an unchanged static date earlier in the snippet never triggers a false positive when
        // non-volatile text (or an appended later date) changes downstream.
        let (before_val, after_val) = before_matches.iter().find_map(|bm| {
            after_matches.iter().find_map(|am| {
                if bm.start == am.start
                    && bm.start <= diff_pos
                    && diff_pos < bm.end.max(am.end)
                    && bm.text != am.text
                {
                    Some((bm.text, am.text))
                } else {
                    None
                }
            })
        })?;

        let wasted = effective_wasted_tokens(ctx);

        Some(RuleFinding {
            rule_code: self.code().to_string(),
            rule_name: self.name().to_string(),
            severity: self.severity(),
            json_path: div.json_path.clone(),
            explanation: format!(
                "Volatile token changed in {} at `{}` (`{before_val}` -> `{after_val}`), invalidating the downstream KV-cache prefix at token {}.",
                div.segment_kind, div.json_path, div.token_offset
            ),
            remediation: "Remove volatile timestamps, wall-clock dates, or per-request UUIDs from the system prompt and prefix. Pass current time only inside the latest appended user message or via a dedicated tool call.".to_string(),
            estimated_wasted_tokens: wasted,
        })
    }
}

fn first_diff_byte(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let min_len = ab.len().min(bb.len());
    let mut i = 0usize;
    while i < min_len && ab[i] == bb[i] {
        i += 1;
    }
    i
}
