use crate::{ProviderSpec, json_u64, parse_sse_json_events};
use http::HeaderMap;
use prefixscope_core::{BlockAlignment, CacheBreakpoint, CacheUsage, PrefixSegment, SegmentKind};
use serde_json::Value;

/// AWS Bedrock Converse API provider, including explicit `cachePoint` markers.
#[derive(Debug, Default, Clone, Copy)]
pub struct BedrockProvider;

impl ProviderSpec for BedrockProvider {
    fn id(&self) -> &'static str {
        "bedrock"
    }
    fn detect_request(&self, path: &str, headers: &HeaderMap, body: &Value) -> bool {
        (path.contains("/model/")
            && (path.contains("/converse") || path.contains("/converse-stream")))
            || headers
                .get("x-prefixscope-provider")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.eq_ignore_ascii_case("bedrock"))
            || body.get("toolConfig").is_some()
    }
    fn extract_prefix_segments(&self, body: &Value) -> Vec<PrefixSegment> {
        let mut out = Vec::new();
        if let Some(v) = body.get("toolConfig").and_then(|v| v.get("tools")) {
            out.push(PrefixSegment::from_value(
                SegmentKind::Tools,
                "$.toolConfig.tools",
                v.clone(),
            ));
        }
        if let Some(v) = body.get("system") {
            out.push(PrefixSegment::from_value(
                SegmentKind::System,
                "$.system",
                v.clone(),
            ));
        }
        if let Some(v) = body.get("messages") {
            out.push(PrefixSegment::from_value(
                SegmentKind::Messages,
                "$.messages",
                v.clone(),
            ));
        }
        out
    }
    fn block_alignment(&self, model: &str) -> BlockAlignment {
        let min = if model.to_ascii_lowercase().contains("claude-3")
            && !model.to_ascii_lowercase().contains("sonnet-3-7")
        {
            2048
        } else {
            1024
        };
        BlockAlignment {
            min_cacheable_tokens: min,
            block_step_tokens: 1,
            max_breakpoints: Some(4),
            uses_explicit_breakpoints: true,
        }
    }
    fn extract_usage(&self, bytes: &[u8]) -> Option<CacheUsage> {
        let mut vals = Vec::new();
        if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
            vals.push(v)
        }
        vals.extend(parse_sse_json_events(bytes));
        vals.into_iter().rev().find_map(|v| parse_bedrock_usage(&v))
    }
    fn ttl_seconds(&self, _: &Value) -> Option<u64> {
        Some(300)
    }
    fn cache_breakpoints(&self, body: &Value, segments: &[PrefixSegment]) -> Vec<CacheBreakpoint> {
        let mut out = Vec::new();
        let mut offset: u64 = 0;
        for s in segments {
            offset = offset.saturating_add(s.token_count);
            if contains_cache_point(body, s.json_path.as_str()) {
                out.push(CacheBreakpoint {
                    segment_kind: s.kind,
                    json_path: s.json_path.clone(),
                    token_offset: offset,
                    ttl_seconds: Some(300),
                    inferred: false,
                });
            }
        }
        out
    }
}
fn contains_cache_point(body: &Value, path: &str) -> bool {
    body.pointer(path.strip_prefix('$').unwrap_or(path))
        .is_some_and(|v| v.to_string().contains("cachePoint"))
        || body.to_string().contains("cachePoint")
}
fn parse_bedrock_usage(v: &Value) -> Option<CacheUsage> {
    let u = v
        .get("usage")
        .or_else(|| v.get("output").and_then(|x| x.get("usage")))?;
    let total = json_u64(u, "inputTokens")?;
    Some(CacheUsage {
        total_input_tokens: total,
        cache_read_tokens: json_u64(u, "cacheReadInputTokens").unwrap_or(0).min(total),
        cache_write_tokens: json_u64(u, "cacheWriteInputTokens").unwrap_or(0).min(total),
        output_tokens: json_u64(u, "outputTokens").unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn parses_converse_usage() {
        let u=BedrockProvider.extract_usage(br#"{"usage":{"inputTokens":300,"cacheReadInputTokens":200,"cacheWriteInputTokens":100,"outputTokens":12}}"#).unwrap();
        assert_eq!(u.cache_read_tokens, 200);
        assert_eq!(u.cache_write_tokens, 100);
    }
    #[test]
    fn detects_converse() {
        assert!(BedrockProvider.detect_request(
            "/model/anthropic.claude-3/converse",
            &HeaderMap::new(),
            &json!({"messages":[]})
        ));
    }
}
