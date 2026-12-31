use std::collections::BTreeMap;

use serde_json::Value;

use crate::canonical::preserve_order_json_string;
use crate::models::{
    BlockAlignment, CacheBreakpoint, CacheUsage, CostEstimate, DivergencePoint, NormalizedTurn,
    PrefixSegment, SegmentKind, SessionReport, TurnReport,
};
use crate::pricing::ModelPricing;
use crate::tokenizer::{ceil_char_boundary, estimate_prefix_tokens_at_byte, floor_char_boundary};

const SNIPPET_BEFORE_BYTES: usize = 48;
const SNIPPET_AFTER_BYTES: usize = 72;
const VALUE_SNIPPET_MAX_BYTES: usize = 120;

/// Result of comparing ordered prefix segments of turn `t-1` and turn `t`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentDiffResult {
    pub matched_prefix_bytes: usize,
    pub matched_prefix_tokens: u64,
    pub divergence: Option<DivergencePoint>,
}

/// Core KV-cache prefix diff and block-survival simulator.
#[derive(Debug, Default, Clone, Copy)]
pub struct PrefixDiffEngine;

impl PrefixDiffEngine {
    /// Compares `curr` against optional `prev` using provider `alignment` and `pricing`.
    /// Handles turn 0 (`prev == None`) cleanly as a cold start.
    #[must_use]
    pub fn compare_turns(
        prev: Option<&NormalizedTurn>,
        curr: &NormalizedTurn,
        alignment: &BlockAlignment,
        pricing: &ModelPricing,
    ) -> TurnReport {
        let curr_visible_tokens = curr.total_tokens();
        let curr_total_tokens = if curr.partial_prefix {
            curr.usage.map_or(curr_visible_tokens, |u| {
                curr_visible_tokens.max(u.total_input_tokens)
            })
        } else {
            curr_visible_tokens
        };
        let actual_hit_rate = curr.usage.map(|u| u.hit_rate());

        let Some(prev_turn) = prev else {
            let cost = compute_cost(
                pricing,
                curr_total_tokens,
                0,
                0,
                curr.usage,
                curr.ttl_seconds,
            );
            return TurnReport {
                turn_index: curr.turn_index,
                timestamp: curr.timestamp,
                elapsed_since_prev_seconds: None,
                ttl_expired: false,
                prev_total_tokens: 0,
                curr_total_tokens,
                prev_cacheable_tokens: 0,
                matched_prefix_tokens: 0,
                survived_cached_tokens: 0,
                busted_tokens: 0,
                potential_hit_rate: 0.0,
                expected_hit_rate: 0.0,
                actual_hit_rate,
                divergence: None,
                cost,
                usage: curr.usage,
                findings: Vec::new(),
                source_file: curr.source_file.clone(),
                source_line: curr.source_line,
            };
        };

        let prev_visible_tokens = prev_turn.total_tokens();
        let prev_total_tokens = if prev_turn.partial_prefix {
            prev_turn.usage.map_or(prev_visible_tokens, |u| {
                prev_visible_tokens.max(u.total_input_tokens)
            })
        } else {
            prev_visible_tokens
        };

        let prev_usage_cached = prev_turn
            .usage
            .map(|u| u.cache_read_tokens.saturating_add(u.cache_write_tokens))
            .unwrap_or(0);
        let partial_has_hidden_cache =
            prev_turn.partial_prefix && prev_usage_cached > prev_visible_tokens;
        let hidden_prefix_tokens = if partial_has_hidden_cache {
            prev_usage_cached.saturating_sub(prev_visible_tokens)
        } else {
            0
        };

        let prev_cacheable_tokens = if partial_has_hidden_cache {
            prev_usage_cached.min(prev_total_tokens)
        } else {
            alignment.cacheable_tokens(prev_total_tokens, &prev_turn.cache_breakpoints)
        };

        let elapsed_secs = (curr.timestamp - prev_turn.timestamp).num_seconds().max(0) as u64;
        let effective_ttl = prev_turn.ttl_seconds.or(curr.ttl_seconds);

        let seg_diff = Self::compare_segments(&prev_turn.segments, &curr.segments);
        let matched_prefix_tokens = if partial_has_hidden_cache {
            if seg_diff.divergence.is_none() {
                prev_cacheable_tokens
                    .max(hidden_prefix_tokens.saturating_add(seg_diff.matched_prefix_tokens))
                    .min(prev_total_tokens)
                    .min(curr_total_tokens)
            } else {
                hidden_prefix_tokens
                    .saturating_add(seg_diff.matched_prefix_tokens)
                    .min(prev_total_tokens)
                    .min(curr_total_tokens)
            }
        } else {
            seg_diff
                .matched_prefix_tokens
                .min(prev_total_tokens)
                .min(curr_total_tokens)
        };

        let (ttl_expired, survived_cached_tokens) = if partial_has_hidden_cache {
            let expired = prev_cacheable_tokens > 0
                && effective_ttl.is_some_and(|ttl| ttl > 0 && elapsed_secs > ttl)
                && curr.usage.is_none_or(|u| u.cache_read_tokens == 0);
            let survived = if expired {
                0
            } else if seg_diff.divergence.is_none() {
                prev_cacheable_tokens.min(curr_total_tokens)
            } else {
                matched_prefix_tokens
                    .min(prev_cacheable_tokens)
                    .min(curr_total_tokens)
            };
            (expired, survived)
        } else if alignment.uses_explicit_breakpoints && !prev_turn.cache_breakpoints.is_empty() {
            // Evaluate per-breakpoint TTL expiry (handles mixed Anthropic 1h + 5m breakpoints accurately).
            let limit = alignment
                .max_breakpoints
                .unwrap_or(prev_turn.cache_breakpoints.len());
            let considered =
                &prev_turn.cache_breakpoints[..prev_turn.cache_breakpoints.len().min(limit)];

            let mut active_bps: Vec<CacheBreakpoint> = Vec::with_capacity(considered.len());
            let mut any_cacheable_expired = false;
            for bp in considered {
                let bp_ttl = bp.ttl_seconds.or(effective_ttl);
                let is_expired = bp_ttl.is_some_and(|ttl| ttl > 0 && elapsed_secs > ttl);
                if is_expired {
                    if bp.token_offset >= alignment.min_cacheable_tokens {
                        any_cacheable_expired = true;
                    }
                } else {
                    active_bps.push(bp.clone());
                }
            }

            let survived = alignment
                .surviving_tokens(matched_prefix_tokens, &active_bps)
                .min(prev_cacheable_tokens)
                .min(curr_total_tokens);
            (any_cacheable_expired, survived)
        } else {
            let expired = prev_cacheable_tokens > 0
                && effective_ttl.is_some_and(|ttl| ttl > 0 && elapsed_secs > ttl);
            let survived = if expired {
                0
            } else {
                alignment
                    .surviving_tokens(matched_prefix_tokens, &prev_turn.cache_breakpoints)
                    .min(prev_cacheable_tokens)
                    .min(curr_total_tokens)
            };
            (expired, survived)
        };

        let busted_tokens = prev_cacheable_tokens.saturating_sub(survived_cached_tokens);

        let potential_hit_rate = if curr_total_tokens == 0 {
            0.0
        } else {
            (prev_cacheable_tokens as f64 / curr_total_tokens as f64).clamp(0.0, 1.0)
        };
        let expected_hit_rate = if curr_total_tokens == 0 {
            0.0
        } else {
            (survived_cached_tokens as f64 / curr_total_tokens as f64).clamp(0.0, 1.0)
        };

        let cost = compute_cost(
            pricing,
            curr_total_tokens,
            survived_cached_tokens,
            busted_tokens,
            curr.usage,
            effective_ttl,
        );

        TurnReport {
            turn_index: curr.turn_index,
            timestamp: curr.timestamp,
            elapsed_since_prev_seconds: Some(elapsed_secs),
            ttl_expired,
            prev_total_tokens,
            curr_total_tokens,
            prev_cacheable_tokens,
            matched_prefix_tokens,
            survived_cached_tokens,
            busted_tokens,
            potential_hit_rate,
            expected_hit_rate,
            actual_hit_rate,
            divergence: seg_diff.divergence,
            cost,
            usage: curr.usage,
            findings: Vec::new(),
            source_file: curr.source_file.clone(),
            source_line: curr.source_line,
        }
    }

    /// Compares two ordered slices of `PrefixSegment` and locates the exact first divergence.
    #[must_use]
    pub fn compare_segments(prev: &[PrefixSegment], curr: &[PrefixSegment]) -> SegmentDiffResult {
        let mut matched_bytes: usize = 0;
        let mut matched_tokens: u64 = 0;

        let shared_len = prev.len().min(curr.len());
        for i in 0..shared_len {
            let p = &prev[i];
            let c = &curr[i];

            if p.kind != c.kind {
                let p_exists_later = curr[i + 1..].iter().any(|seg| seg.kind == p.kind);
                if !p_exists_later {
                    return SegmentDiffResult {
                        matched_prefix_bytes: matched_bytes,
                        matched_prefix_tokens: matched_tokens,
                        divergence: Some(DivergencePoint {
                            byte_offset: matched_bytes,
                            token_offset: matched_tokens,
                            json_path: p.json_path.clone(),
                            segment_kind: p.kind,
                            before_snippet: snippet_for_segment(p),
                            after_snippet: "<removed segment>".to_string(),
                        }),
                    };
                }
                return SegmentDiffResult {
                    matched_prefix_bytes: matched_bytes,
                    matched_prefix_tokens: matched_tokens,
                    divergence: Some(DivergencePoint {
                        byte_offset: matched_bytes,
                        token_offset: matched_tokens,
                        json_path: c.json_path.clone(),
                        segment_kind: c.kind,
                        before_snippet: "<absent segment>".to_string(),
                        after_snippet: snippet_for_segment(c),
                    }),
                };
            }

            // Fast path: identical SHA-256 and serialized bytes.
            if p.sha256 == c.sha256 && p.canonical_bytes == c.canonical_bytes {
                matched_bytes = matched_bytes.saturating_add(p.canonical_bytes.len());
                matched_tokens = matched_tokens.saturating_add(p.token_count);
                continue;
            }

            // Hash-only segment fast path: no raw prompt bytes on disk.
            if p.value.is_null()
                && c.value.is_null()
                && p.canonical_bytes.is_empty()
                && c.canonical_bytes.is_empty()
            {
                if p.kind == SegmentKind::Messages {
                    if !p.item_hashes.is_empty() || !c.item_hashes.is_empty() {
                        let shared_items = p.item_hashes.len().min(c.item_hashes.len());
                        let total_prev_items = p.item_hashes.len().max(1) as u64;
                        for idx in 0..shared_items {
                            if p.item_hashes[idx] != c.item_hashes[idx] {
                                let local_tokens =
                                    p.token_count.saturating_mul(idx as u64) / total_prev_items;
                                let tok_off = matched_tokens.saturating_add(local_tokens);
                                return SegmentDiffResult {
                                    matched_prefix_bytes: matched_bytes,
                                    matched_prefix_tokens: tok_off,
                                    divergence: Some(DivergencePoint {
                                        byte_offset: matched_bytes,
                                        token_offset: tok_off,
                                        json_path: format!(
                                            "{}[{}]",
                                            p.json_path,
                                            idx.saturating_add(p.array_index_offset)
                                        ),
                                        segment_kind: p.kind,
                                        before_snippet: format!(
                                            "sha256:{}",
                                            short_hash(&p.item_hashes[idx])
                                        ),
                                        after_snippet: format!(
                                            "sha256:{}",
                                            short_hash(&c.item_hashes[idx])
                                        ),
                                    }),
                                };
                            }
                        }
                        if c.item_hashes.len() >= p.item_hashes.len() {
                            // Pure append-only growth in hash-only mode preserves prior prefix.
                            matched_tokens = matched_tokens.saturating_add(p.token_count);
                            continue;
                        }
                        // Destructive truncation in hash-only mode (`c.item_hashes.len() < p.item_hashes.len()`).
                        let local_tokens =
                            p.token_count.saturating_mul(shared_items as u64) / total_prev_items;
                        let tok_off = matched_tokens.saturating_add(local_tokens);
                        return SegmentDiffResult {
                            matched_prefix_bytes: matched_bytes,
                            matched_prefix_tokens: tok_off,
                            divergence: Some(DivergencePoint {
                                byte_offset: matched_bytes,
                                token_offset: tok_off,
                                json_path: format!(
                                    "{}[{}]",
                                    p.json_path,
                                    shared_items.saturating_add(p.array_index_offset)
                                ),
                                segment_kind: p.kind,
                                before_snippet: format!(
                                    "sha256:{}",
                                    short_hash(&p.item_hashes[shared_items])
                                ),
                                after_snippet: "<removed element>".to_string(),
                            }),
                        };
                    }

                    // Legacy hash-only fallback when per-item hashes were not recorded.
                    if c.token_count >= p.token_count {
                        matched_tokens = matched_tokens.saturating_add(p.token_count);
                        continue;
                    }
                } else if p.kind == SegmentKind::Tools
                    && (!p.item_hashes.is_empty() || !c.item_hashes.is_empty())
                {
                    let shared_items = p.item_hashes.len().min(c.item_hashes.len());
                    let total_prev_items = p.item_hashes.len().max(1) as u64;
                    for idx in 0..shared_items {
                        if p.item_hashes[idx] != c.item_hashes[idx] {
                            let local_tokens =
                                p.token_count.saturating_mul(idx as u64) / total_prev_items;
                            let tok_off = matched_tokens.saturating_add(local_tokens);
                            return SegmentDiffResult {
                                matched_prefix_bytes: matched_bytes,
                                matched_prefix_tokens: tok_off,
                                divergence: Some(DivergencePoint {
                                    byte_offset: matched_bytes,
                                    token_offset: tok_off,
                                    json_path: format!(
                                        "{}[{}]",
                                        p.json_path,
                                        idx.saturating_add(p.array_index_offset)
                                    ),
                                    segment_kind: p.kind,
                                    before_snippet: format!(
                                        "sha256:{}",
                                        short_hash(&p.item_hashes[idx])
                                    ),
                                    after_snippet: format!(
                                        "sha256:{}",
                                        short_hash(&c.item_hashes[idx])
                                    ),
                                }),
                            };
                        }
                    }
                }

                let p_short = short_hash(&p.sha256);
                let c_short = short_hash(&c.sha256);
                return SegmentDiffResult {
                    matched_prefix_bytes: matched_bytes,
                    matched_prefix_tokens: matched_tokens,
                    divergence: Some(DivergencePoint {
                        byte_offset: matched_bytes,
                        token_offset: matched_tokens,
                        json_path: p.json_path.clone(),
                        segment_kind: p.kind,
                        before_snippet: format!("sha256:{p_short}"),
                        after_snippet: format!("sha256:{c_short}"),
                    }),
                };
            }

            // Special case: healthy append-only growth at the tail of `Messages`.
            if p.kind == SegmentKind::Messages && is_array_pure_append(&p.value, &c.value) {
                matched_bytes = matched_bytes.saturating_add(p.canonical_bytes.len());
                matched_tokens = matched_tokens.saturating_add(p.token_count);
                continue;
            }

            // Compute exact local byte and token offsets plus recursive JSON path.
            let local_byte = first_diff_byte_boundary(&p.canonical_bytes, &c.canonical_bytes);
            let local_tokens =
                estimate_prefix_tokens_at_byte(&p.canonical_bytes, local_byte).min(p.token_count);

            let (json_path, before_snippet, after_snippet) =
                locate_json_divergence(&p.json_path, &p.value, &c.value, p.array_index_offset);

            let total_byte = matched_bytes.saturating_add(local_byte);
            let total_tok = matched_tokens.saturating_add(local_tokens);
            return SegmentDiffResult {
                matched_prefix_bytes: total_byte,
                matched_prefix_tokens: total_tok,
                divergence: Some(DivergencePoint {
                    byte_offset: total_byte,
                    token_offset: total_tok,
                    json_path,
                    segment_kind: p.kind,
                    before_snippet,
                    after_snippet,
                }),
            };
        }

        // Handle segment count mismatch after all shared segments matched identically.
        if curr.len() < prev.len() {
            let missing = &prev[shared_len];
            return SegmentDiffResult {
                matched_prefix_bytes: matched_bytes,
                matched_prefix_tokens: matched_tokens,
                divergence: Some(DivergencePoint {
                    byte_offset: matched_bytes,
                    token_offset: matched_tokens,
                    json_path: missing.json_path.clone(),
                    segment_kind: missing.kind,
                    before_snippet: snippet_for_segment(missing),
                    after_snippet: "<removed segment>".to_string(),
                }),
            };
        }

        if curr.len() > prev.len() {
            let added = &curr[shared_len];
            // Appending a `Messages` segment after a `Tools`/`System`-only turn is a pure append.
            if added.kind != SegmentKind::Messages {
                return SegmentDiffResult {
                    matched_prefix_bytes: matched_bytes,
                    matched_prefix_tokens: matched_tokens,
                    divergence: Some(DivergencePoint {
                        byte_offset: matched_bytes,
                        token_offset: matched_tokens,
                        json_path: added.json_path.clone(),
                        segment_kind: added.kind,
                        before_snippet: "<absent segment>".to_string(),
                        after_snippet: snippet_for_segment(added),
                    }),
                };
            }
        }

        SegmentDiffResult {
            matched_prefix_bytes: matched_bytes,
            matched_prefix_tokens: matched_tokens,
            divergence: None,
        }
    }

    /// Aggregates a sequence of `TurnReport`s into a `SessionReport`.
    #[must_use]
    pub fn summarize_session(
        session_id: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
        turns: Vec<TurnReport>,
    ) -> SessionReport {
        let total_turns = turns.len();
        let total_input_tokens: u64 = turns
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.curr_total_tokens));
        let total_survived_cached_tokens: u64 = turns
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.survived_cached_tokens));
        let total_busted_tokens: u64 = turns
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.busted_tokens));

        let repeat_input_tokens: u64 = turns
            .iter()
            .skip(1)
            .fold(0u64, |acc, t| acc.saturating_add(t.curr_total_tokens));
        let repeat_survived_tokens: u64 = turns
            .iter()
            .skip(1)
            .fold(0u64, |acc, t| acc.saturating_add(t.survived_cached_tokens));

        let overall_expected_hit_rate = if repeat_input_tokens == 0 {
            0.0
        } else {
            (repeat_survived_tokens as f64 / repeat_input_tokens as f64).clamp(0.0, 1.0)
        };

        // Compute overall_actual_hit_rate strictly over repeat turns (excluding cold-start turn 0),
        // matching overall_expected_hit_rate semantics.
        let mut actual_total_input: u64 = 0;
        let mut actual_total_cached: u64 = 0;
        let mut has_usage = false;
        for turn in turns.iter().skip(1) {
            if let Some(usage) = turn.usage {
                has_usage = true;
                actual_total_input = actual_total_input.saturating_add(usage.total_input_tokens);
                actual_total_cached = actual_total_cached.saturating_add(usage.cache_read_tokens);
            }
        }
        let overall_actual_hit_rate = if has_usage && actual_total_input > 0 {
            Some((actual_total_cached as f64 / actual_total_input as f64).clamp(0.0, 1.0))
        } else {
            None
        };

        let total_estimated_input_usd: f64 = turns
            .iter()
            .fold(0.0_f64, |acc, t| acc + t.cost.estimated_input_usd);
        let total_wasted_usd: f64 = turns.iter().fold(0.0_f64, |acc, t| acc + t.cost.wasted_usd);
        let total_saved_usd: f64 = turns.iter().fold(0.0_f64, |acc, t| acc + t.cost.saved_usd);

        let mut findings_by_code: BTreeMap<String, usize> = BTreeMap::new();
        for turn in &turns {
            for finding in &turn.findings {
                let entry = findings_by_code
                    .entry(finding.rule_code.clone())
                    .or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }

        SessionReport {
            session_id: session_id.into(),
            provider: provider.into(),
            model: model.into(),
            total_turns,
            total_input_tokens,
            total_survived_cached_tokens,
            total_busted_tokens,
            overall_expected_hit_rate,
            overall_actual_hit_rate,
            total_estimated_input_usd,
            total_wasted_usd,
            total_saved_usd,
            turns,
            findings_by_code,
        }
    }
}

fn short_hash(s: &str) -> &str {
    &s[..floor_char_boundary(s, 12)]
}

fn snippet_for_segment(seg: &PrefixSegment) -> String {
    if seg.canonical_bytes.is_empty() && seg.value.is_null() {
        format!("sha256:{}", short_hash(&seg.sha256))
    } else {
        truncate_utf8(&seg.canonical_bytes, VALUE_SNIPPET_MAX_BYTES)
    }
}

fn compute_cost(
    pricing: &ModelPricing,
    curr_total_tokens: u64,
    survived_cached_tokens: u64,
    busted_tokens: u64,
    usage: Option<CacheUsage>,
    ttl_seconds: Option<u64>,
) -> CostEstimate {
    let write_price = pricing.effective_cache_write_price(ttl_seconds);
    let read_price = pricing.cache_read_per_million_usd;
    let input_price = pricing.input_per_million_usd;

    let estimated_input_usd = if let Some(u) = usage {
        let uncached = u.uncached_input_tokens() as f64 / 1_000_000.0;
        let reads = u.cache_read_tokens as f64 / 1_000_000.0;
        let writes = u.cache_write_tokens as f64 / 1_000_000.0;
        uncached * input_price + reads * read_price + writes * write_price
    } else {
        let uncached =
            curr_total_tokens.saturating_sub(survived_cached_tokens) as f64 / 1_000_000.0;
        let reads = survived_cached_tokens as f64 / 1_000_000.0;
        uncached * input_price + reads * read_price
    };

    let miss_unit_price = write_price.max(input_price);
    let wasted_usd = (busted_tokens as f64 / 1_000_000.0) * (miss_unit_price - read_price).max(0.0);

    let effective_cached = usage
        .map(|u| u.cache_read_tokens)
        .unwrap_or(survived_cached_tokens);
    let saved_usd = (effective_cached as f64 / 1_000_000.0) * (input_price - read_price).max(0.0);

    CostEstimate {
        estimated_input_usd,
        wasted_usd,
        saved_usd,
    }
}

fn is_array_pure_append(prev: &Value, curr: &Value) -> bool {
    let (Value::Array(p_arr), Value::Array(c_arr)) = (prev, curr) else {
        return false;
    };
    if c_arr.len() < p_arr.len() {
        return false;
    }
    for (p_item, c_item) in p_arr.iter().zip(c_arr.iter()) {
        if preserve_order_json_string(p_item) != preserve_order_json_string(c_item) {
            return false;
        }
    }
    true
}

fn first_diff_byte_boundary(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let min_len = ab.len().min(bb.len());
    let mut idx = 0usize;
    while idx < min_len && ab[idx] == bb[idx] {
        idx += 1;
    }
    floor_char_boundary(a, idx)
}

fn locate_json_divergence(
    path: &str,
    prev: &Value,
    curr: &Value,
    root_array_offset: usize,
) -> (String, String, String) {
    match (prev, curr) {
        (Value::Object(p_map), Value::Object(c_map)) => {
            let p_entries: Vec<(&String, &Value)> = p_map.iter().collect();
            let c_entries: Vec<(&String, &Value)> = c_map.iter().collect();
            let shared = p_entries.len().min(c_entries.len());

            for i in 0..shared {
                let (pk, pv) = p_entries[i];
                let (ck, cv) = c_entries[i];
                if pk != ck {
                    let child_path = format_object_path(path, ck);
                    return (
                        child_path,
                        format!("key `{pk}` (pos {i})"),
                        format!("key `{ck}` (pos {i})"),
                    );
                }
                if preserve_order_json_string(pv) != preserve_order_json_string(cv) {
                    let child_path = format_object_path(path, pk);
                    return locate_json_divergence(&child_path, pv, cv, 0);
                }
            }

            if c_entries.len() > p_entries.len() {
                let (ck, cv) = c_entries[shared];
                let child_path = format_object_path(path, ck);
                return (
                    child_path,
                    "<absent key>".to_string(),
                    truncate_utf8(&preserve_order_json_string(cv), VALUE_SNIPPET_MAX_BYTES),
                );
            }
            if p_entries.len() > c_entries.len() {
                let (pk, pv) = p_entries[shared];
                let child_path = format_object_path(path, pk);
                return (
                    child_path,
                    truncate_utf8(&preserve_order_json_string(pv), VALUE_SNIPPET_MAX_BYTES),
                    "<removed key>".to_string(),
                );
            }

            (
                path.to_string(),
                truncate_utf8(&preserve_order_json_string(prev), VALUE_SNIPPET_MAX_BYTES),
                truncate_utf8(&preserve_order_json_string(curr), VALUE_SNIPPET_MAX_BYTES),
            )
        }
        (Value::Array(p_arr), Value::Array(c_arr)) => {
            let shared = p_arr.len().min(c_arr.len());
            for i in 0..shared {
                if preserve_order_json_string(&p_arr[i]) != preserve_order_json_string(&c_arr[i]) {
                    let child_path = format!("{path}[{}]", i.saturating_add(root_array_offset));
                    return locate_json_divergence(&child_path, &p_arr[i], &c_arr[i], 0);
                }
            }
            if c_arr.len() > p_arr.len() {
                let child_path = format!("{path}[{}]", shared.saturating_add(root_array_offset));
                return (
                    child_path,
                    "<end of array>".to_string(),
                    truncate_utf8(
                        &preserve_order_json_string(&c_arr[shared]),
                        VALUE_SNIPPET_MAX_BYTES,
                    ),
                );
            }
            if p_arr.len() > c_arr.len() {
                let child_path = format!("{path}[{}]", shared.saturating_add(root_array_offset));
                return (
                    child_path,
                    truncate_utf8(
                        &preserve_order_json_string(&p_arr[shared]),
                        VALUE_SNIPPET_MAX_BYTES,
                    ),
                    "<removed element>".to_string(),
                );
            }
            (
                path.to_string(),
                truncate_utf8(&preserve_order_json_string(prev), VALUE_SNIPPET_MAX_BYTES),
                truncate_utf8(&preserve_order_json_string(curr), VALUE_SNIPPET_MAX_BYTES),
            )
        }
        (Value::String(ps), Value::String(cs)) => {
            let diff_idx = first_diff_byte_boundary(ps, cs);
            (
                path.to_string(),
                context_window(ps, diff_idx),
                context_window(cs, diff_idx),
            )
        }
        _ => (
            path.to_string(),
            truncate_utf8(&preserve_order_json_string(prev), VALUE_SNIPPET_MAX_BYTES),
            truncate_utf8(&preserve_order_json_string(curr), VALUE_SNIPPET_MAX_BYTES),
        ),
    }
}

fn format_object_path(parent: &str, key: &str) -> String {
    if key
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        && !key.is_empty()
    {
        format!("{parent}.{key}")
    } else {
        format!("{parent}[{key:?}]")
    }
}

fn context_window(s: &str, diff_byte: usize) -> String {
    let start = floor_char_boundary(s, diff_byte.saturating_sub(SNIPPET_BEFORE_BYTES));
    let end = ceil_char_boundary(s, diff_byte.saturating_add(SNIPPET_AFTER_BYTES));
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    out.push_str(&s[start..end]);
    if end < s.len() {
        out.push_str("...");
    }
    out
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let end = floor_char_boundary(s, max_bytes);
    format!("{}...", &s[..end])
}

#[cfg(test)]
mod tests {
    use chrono::Duration;
    use serde_json::json;

    use super::*;
    use crate::models::CacheBreakpoint;
    use crate::pricing::PricingTable;

    fn make_turn(
        idx: usize,
        ts_offset_secs: i64,
        segments: Vec<PrefixSegment>,
        breakpoints: Vec<CacheBreakpoint>,
        ttl: Option<u64>,
    ) -> NormalizedTurn {
        NormalizedTurn {
            turn_index: idx,
            session_id: "sess-1".to_string(),
            provider: "openai".to_string(),
            model: "gpt-4o".to_string(),
            timestamp: chrono::DateTime::from_timestamp(1_767_000_000, 0).expect("ts")
                + Duration::seconds(ts_offset_secs),
            segments,
            cache_breakpoints: breakpoints,
            ttl_seconds: ttl,
            usage: None,
            raw_request: None,
            partial_prefix: false,
            source_file: None,
            source_line: None,
        }
    }

    #[test]
    fn first_turn_is_clean_cold_start() {
        let seg =
            PrefixSegment::from_value(SegmentKind::System, "$.system", json!("You are helpful."));
        let t0 = make_turn(0, 0, vec![seg], vec![], Some(300));
        let align = BlockAlignment {
            min_cacheable_tokens: 1024,
            block_step_tokens: 128,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        };
        let pricing = PricingTable::builtin().lookup("openai", "gpt-4o");

        let report = PrefixDiffEngine::compare_turns(None, &t0, &align, &pricing);
        assert_eq!(report.turn_index, 0);
        assert!(report.divergence.is_none());
        assert_eq!(report.busted_tokens, 0);
        assert_eq!(report.survived_cached_tokens, 0);
        assert!((report.expected_hit_rate - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn pure_append_preserves_all_cacheable_blocks() {
        let long_sys = "stable instruction word ".repeat(600);
        let s0 = vec![
            PrefixSegment::from_value(SegmentKind::System, "$.system", json!(long_sys)),
            PrefixSegment::from_value(
                SegmentKind::Messages,
                "$.messages",
                json!([{"role": "user", "content": "Hello"}]),
            ),
        ];
        let s1 = vec![
            PrefixSegment::from_value(SegmentKind::System, "$.system", json!(long_sys)),
            PrefixSegment::from_value(
                SegmentKind::Messages,
                "$.messages",
                json!([
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!"},
                    {"role": "user", "content": "How are you?"}
                ]),
            ),
        ];

        let t0 = make_turn(0, 0, s0, vec![], Some(300));
        let t1 = make_turn(1, 15, s1, vec![], Some(300));
        let align = BlockAlignment {
            min_cacheable_tokens: 1024,
            block_step_tokens: 128,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        };
        let pricing = PricingTable::builtin().lookup("openai", "gpt-4o");

        let report = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
        assert!(report.divergence.is_none());
        assert_eq!(report.busted_tokens, 0);
        assert!(report.survived_cached_tokens >= 1024);
        assert!(report.expected_hit_rate > 0.90);
        assert!((report.cost.wasted_usd - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn openai_block_boundary_partial_survival_vs_full_bust() {
        let align = BlockAlignment {
            min_cacheable_tokens: 1024,
            block_step_tokens: 128,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        };
        let pricing = PricingTable::builtin().lookup("openai", "gpt-4o");

        let prefix_1500 = "alpha beta gamma delta ".repeat(375);
        let tail_a = "epsilon zeta eta theta ".repeat(175);
        let tail_b = "omega sigma kappa lambda ".repeat(175);

        let t0 = make_turn(
            0,
            0,
            vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!(format!("{prefix_1500}{tail_a}")),
            )],
            vec![],
            Some(300),
        );
        let t1 = make_turn(
            1,
            10,
            vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!(format!("{prefix_1500}{tail_b}")),
            )],
            vec![],
            Some(300),
        );

        let partial = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
        assert!(partial.divergence.is_some());
        assert!(
            partial.survived_cached_tokens >= 1024,
            "mutation around token 1500 must preserve at least first 1024-token block, survived={}",
            partial.survived_cached_tokens
        );
        assert!(partial.busted_tokens > 0);
        assert!(partial.cost.wasted_usd > 0.0);

        let prefix_200 = "alpha beta gamma delta ".repeat(45);
        let rest_a = "alpha beta gamma delta ".repeat(500);
        let rest_b = "omega sigma kappa lambda ".repeat(500);

        let early0 = make_turn(
            0,
            0,
            vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!(format!("{prefix_200}{rest_a}")),
            )],
            vec![],
            Some(300),
        );
        let early1 = make_turn(
            1,
            10,
            vec![PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                json!(format!("{prefix_200}{rest_b}")),
            )],
            vec![],
            Some(300),
        );

        let busted = PrefixDiffEngine::compare_turns(Some(&early0), &early1, &align, &pricing);
        assert!(busted.divergence.is_some());
        assert_eq!(
            busted.survived_cached_tokens, 0,
            "mutation before 1024 tokens must bust entire OpenAI cache"
        );
        assert_eq!(busted.busted_tokens, busted.prev_cacheable_tokens);
        assert!(busted.busted_tokens >= 1024);
    }

    #[test]
    fn ttl_expiry_zeros_survived_tokens_even_without_divergence() {
        let long_sys = "stable instruction word ".repeat(600);
        let seg = PrefixSegment::from_value(SegmentKind::System, "$.system", json!(long_sys));
        let t0 = make_turn(0, 0, vec![seg.clone()], vec![], Some(300));
        let t1 = make_turn(1, 360, vec![seg], vec![], Some(300));
        let align = BlockAlignment {
            min_cacheable_tokens: 1024,
            block_step_tokens: 128,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        };
        let pricing = PricingTable::builtin().lookup("openai", "gpt-4o");

        let report = PrefixDiffEngine::compare_turns(Some(&t0), &t1, &align, &pricing);
        assert!(report.ttl_expired);
        assert!(report.divergence.is_none());
        assert_eq!(report.survived_cached_tokens, 0);
        assert_eq!(report.busted_tokens, report.prev_cacheable_tokens);
    }
}
