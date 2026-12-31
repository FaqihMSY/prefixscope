use crate::{OpenAiProvider, ProviderSpec};
use http::HeaderMap;
use prefixscope_core::{BlockAlignment, CacheBreakpoint, CacheUsage, PrefixSegment};
use serde_json::Value;

/// Alibaba DashScope and Moonshot Kimi OpenAI-compatible prompt caching.
#[derive(Debug, Default, Clone, Copy)]
pub struct DashscopeProvider;

impl ProviderSpec for DashscopeProvider {
    fn id(&self) -> &'static str {
        "dashscope"
    }
    fn detect_request(&self, path: &str, _headers: &HeaderMap, body: &Value) -> bool {
        path.contains("dashscope")
            || body.get("model").and_then(Value::as_str).is_some_and(|m| {
                let m = m.to_ascii_lowercase();
                m.starts_with("qwen-") || m.starts_with("kimi-") || m.starts_with("moonshot-")
            })
    }
    fn extract_prefix_segments(&self, body: &Value) -> Vec<PrefixSegment> {
        OpenAiProvider.extract_prefix_segments(body)
    }
    fn block_alignment(&self, _model: &str) -> BlockAlignment {
        BlockAlignment {
            min_cacheable_tokens: 1024,
            block_step_tokens: 128,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        }
    }
    fn extract_usage(&self, bytes: &[u8]) -> Option<CacheUsage> {
        OpenAiProvider.extract_usage(bytes)
    }
    fn ttl_seconds(&self, _body: &Value) -> Option<u64> {
        Some(300)
    }
    fn cache_breakpoints(&self, body: &Value, segments: &[PrefixSegment]) -> Vec<CacheBreakpoint> {
        let mut offset: u64 = 0;
        let mut result = Vec::new();
        for segment in segments {
            offset = offset.saturating_add(segment.token_count);
            if contains_cache_control(body, &segment.json_path) {
                result.push(CacheBreakpoint {
                    segment_kind: segment.kind,
                    json_path: segment.json_path.clone(),
                    token_offset: offset,
                    ttl_seconds: Some(300),
                    inferred: false,
                });
            }
        }
        result
    }
}
fn contains_cache_control(body: &Value, path: &str) -> bool {
    if path == "$.tools" {
        return body
            .get("tools")
            .is_some_and(|v| v.to_string().contains("cache_control"));
    }
    body.to_string().contains("cache_control")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn detects_qwen_and_alignment() {
        assert!(DashscopeProvider.detect_request(
            "/compatible-mode/v1/chat/completions",
            &HeaderMap::new(),
            &json!({"model":"qwen-plus"})
        ));
        assert_eq!(
            DashscopeProvider
                .block_alignment("qwen-plus")
                .min_cacheable_tokens,
            1024
        );
    }
}
