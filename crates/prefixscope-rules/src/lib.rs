pub mod ps001_timestamp;
pub mod ps002_tool_order;
pub mod ps003_mid_session_tool_shift;
pub mod ps004_dynamic_prepend;
pub mod ps005_history_mutation;
pub mod ps006_ttl_expiry;
pub mod ps007_breakpoint_misaligned;
pub mod ps008_destructive_compaction;
pub mod ps009_tool_description_drift;
pub mod ps010_missing_cache_control;
pub mod ps011_model_switch;
pub mod ps012_unsorted_list_in_system;
pub mod ps013_volatile_cache_key;
pub mod registry;

use std::sync::OnceLock;

use prefixscope_core::{
    BlockAlignment, NormalizedTurn, RuleFinding, Severity, TurnReport, canonical_json_string,
    canonicalize_tools_sorted, preserve_order_json_string,
};
use regex::Regex;
use serde_json::{Value, json};

pub use ps001_timestamp::Ps001VolatileTimestamp;
pub use ps002_tool_order::Ps002ToolOrder;
pub use ps003_mid_session_tool_shift::Ps003MidSessionToolShift;
pub use ps004_dynamic_prepend::Ps004DynamicPrepend;
pub use ps005_history_mutation::Ps005HistoryMutation;
pub use ps006_ttl_expiry::Ps006TtlExpiry;
pub use ps007_breakpoint_misaligned::Ps007BreakpointMisaligned;
pub use ps008_destructive_compaction::Ps008DestructiveCompaction;
pub use ps009_tool_description_drift::Ps009ToolDescriptionDrift;
pub use ps010_missing_cache_control::Ps010MissingCacheControl;
pub use ps011_model_switch::Ps011ModelSwitch;
pub use ps012_unsorted_list_in_system::Ps012UnsortedListInSystem;
pub use ps013_volatile_cache_key::Ps013VolatileCacheKey;
pub use registry::RuleRegistry;

/// Context passed into every `CacheRule` for classifying cache misses or misconfigurations.
#[derive(Debug, Clone)]
pub struct TurnDiffContext<'a> {
    pub prev_turn: Option<&'a NormalizedTurn>,
    pub curr_turn: &'a NormalizedTurn,
    pub diff: &'a TurnReport,
    pub alignment: &'a BlockAlignment,
}

/// Pluggable root-cause detection rule (`PS001`..`PS008` and custom extensions).
pub trait CacheRule: Send + Sync {
    /// Stable rule code (e.g. "PS001").
    fn code(&self) -> &'static str;
    /// Kebab-case rule name (e.g. "volatile-timestamp-in-prefix").
    fn name(&self) -> &'static str;
    /// Finding severity (`Error`, `Warning`, `Info`).
    fn severity(&self) -> Severity;
    /// Concise human-readable description of what this rule detects.
    fn description(&self) -> &'static str;
    /// Inspects `ctx` and emits a `RuleFinding` when this rule matches.
    fn check(&self, ctx: &TurnDiffContext<'_>) -> Option<RuleFinding>;
}

/// Computes estimated wasted tokens for a rule finding, falling back to invalidated prefix tokens
/// when a provider has no explicit cache breakpoints set yet.
pub(crate) fn effective_wasted_tokens(ctx: &TurnDiffContext<'_>) -> u64 {
    if ctx.diff.busted_tokens > 0 {
        return ctx.diff.busted_tokens;
    }
    if ctx.diff.divergence.is_some() {
        return ctx
            .diff
            .prev_total_tokens
            .saturating_sub(ctx.diff.matched_prefix_tokens);
    }
    if ctx.diff.ttl_expired {
        return ctx
            .diff
            .prev_cacheable_tokens
            .max(ctx.diff.prev_total_tokens);
    }
    0
}

/// A validated volatile token span inside a text snippet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VolatileMatch<'a> {
    pub start: usize,
    pub end: usize,
    pub text: &'a str,
}

/// Compiled regex matching volatile timestamps, valid dates/times, UUIDs, and Unix epochs.
pub(crate) fn volatile_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?:",
            r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])[T ](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?",
            r"|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            r"|\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:\s+\d{4})?(?:\s+(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?)?",
            r"|\b\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b",
            r"|\b(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\b",
            r"|\b(?:1[6-9]|20)\d{8}(?:\d{3})?\b",
            r")"
        ))
        .expect("valid volatile token regex")
    })
}

/// Finds all validated volatile tokens in `text`, filtering out false HH:MM:SS hits inside
/// MAC addresses (`aa:12:34:56:bb:cc`) or IPv6 addresses (`2001:db8:12:34:56::1`).
pub(crate) fn find_volatile_matches(text: &str) -> Vec<VolatileMatch<'_>> {
    let bytes = text.as_bytes();
    let re = volatile_token_regex();
    let mut matches = Vec::new();

    for m in re.find_iter(text) {
        let s = m.as_str();
        if is_bare_hms(s) {
            let prev_byte = m.start().checked_sub(1).and_then(|i| bytes.get(i)).copied();
            let next_byte = bytes.get(m.end()).copied();
            if matches!(prev_byte, Some(b':')) || matches!(next_byte, Some(b':')) {
                continue;
            }
            if prev_byte.is_some_and(|b| b.is_ascii_alphanumeric())
                || next_byte.is_some_and(|b| b.is_ascii_alphanumeric())
            {
                continue;
            }
        }
        matches.push(VolatileMatch {
            start: m.start(),
            end: m.end(),
            text: s,
        });
    }

    matches
}

fn is_bare_hms(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 8 && b[2] == b':' && b[5] == b':'
}

fn mask_volatile_tokens(text: &str) -> String {
    let matches = find_volatile_matches(text);
    if matches.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for m in matches {
        if m.start >= cursor {
            out.push_str(&text[cursor..m.start]);
            out.push_str("<VOLATILE>");
            cursor = m.end;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

/// Returns true iff `prev_text` and `curr_text` differ ONLY in validated volatile tokens (timestamps/UUIDs).
pub(crate) fn is_volatile_only_change(prev_text: &str, curr_text: &str) -> bool {
    if prev_text == curr_text {
        return false;
    }
    let prev_masked = mask_volatile_tokens(prev_text);
    let curr_masked = mask_volatile_tokens(curr_text);
    prev_masked == curr_masked
}

/// Kind of non-deterministic reordering detected in `tools` (`PS002`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolReorderKind {
    JsonKeyOrder,
    ArrayPermutation,
}

/// Checks whether two differing `tools` JSON values are semantically identical except for
/// object key order or array element permutation.
pub(crate) fn detect_pure_tool_reordering(
    prev_tools: &Value,
    curr_tools: &Value,
) -> Option<ToolReorderKind> {
    if preserve_order_json_string(prev_tools) == preserve_order_json_string(curr_tools) {
        return None;
    }

    if canonical_json_string(prev_tools) == canonical_json_string(curr_tools) {
        return Some(ToolReorderKind::JsonKeyOrder);
    }

    let prev_sorted = canonicalize_tools_sorted(&json!({ "tools": prev_tools }));
    let curr_sorted = canonicalize_tools_sorted(&json!({ "tools": curr_tools }));
    if preserve_order_json_string(&prev_sorted) == preserve_order_json_string(&curr_sorted) {
        return Some(ToolReorderKind::ArrayPermutation);
    }

    None
}

/// Classification of destructive history compaction patterns (`PS008`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompactionKind {
    TruncatedHistory,
    SlidingWindowEviction,
    HeadSummaryOverwrite,
}

const COMPACTION_MARKERS: &[&str] = &[
    "summary of",
    "conversation summary",
    "compacted",
    "previous conversation",
    "earlier conversation",
    "prior context",
    "<summary>",
];

/// Classifies whether a divergence in `messages` was caused by destructive compaction (`PS008`).
/// Inspects the first differing message index so compaction that preserves `messages[0]` and
/// summarizes `messages[1..]` is also accurately classified.
pub(crate) fn detect_destructive_compaction(
    prev_msgs: &[Value],
    curr_msgs: &[Value],
) -> Option<CompactionKind> {
    if curr_msgs.len() < prev_msgs.len() {
        return Some(CompactionKind::TruncatedHistory);
    }

    let shared = prev_msgs.len().min(curr_msgs.len());
    let mut first_diff = None;
    for i in 0..shared {
        let p_str = preserve_order_json_string(&prev_msgs[i]);
        let c_str = preserve_order_json_string(&curr_msgs[i]);
        if p_str != c_str {
            first_diff = Some((i, p_str, c_str));
            break;
        }
    }

    let (diff_idx, p_str, c_str) = first_diff?;

    if prev_msgs
        .iter()
        .skip(diff_idx.saturating_add(1))
        .any(|pm| preserve_order_json_string(pm) == c_str)
    {
        return Some(CompactionKind::SlidingWindowEviction);
    }

    let p_lc = p_str.to_ascii_lowercase();
    let c_lc = c_str.to_ascii_lowercase();
    if COMPACTION_MARKERS
        .iter()
        .any(|marker| c_lc.contains(marker) && !p_lc.contains(marker))
    {
        return Some(CompactionKind::HeadSummaryOverwrite);
    }

    None
}

/// Hash-only compaction classifier using per-message SHA-256 `item_hashes`.
pub(crate) fn detect_destructive_compaction_hashes(
    prev_hashes: &[String],
    curr_hashes: &[String],
) -> Option<CompactionKind> {
    if prev_hashes.is_empty() && curr_hashes.is_empty() {
        return None;
    }
    if curr_hashes.len() < prev_hashes.len() {
        return Some(CompactionKind::TruncatedHistory);
    }

    let shared = prev_hashes.len().min(curr_hashes.len());
    let first_diff = (0..shared).find(|&i| prev_hashes[i] != curr_hashes[i])?;

    if prev_hashes
        .iter()
        .skip(first_diff.saturating_add(1))
        .any(|ph| ph == &curr_hashes[first_diff])
    {
        return Some(CompactionKind::SlidingWindowEviction);
    }

    None
}
