use crate::{OpenAiProvider, ProviderSpec};
use http::HeaderMap;
use prefixscope_core::{BlockAlignment, CacheBreakpoint, CacheUsage, PrefixSegment};
use serde_json::Value;

/// xAI Grok automatic prompt caching over OpenAI-compatible endpoints.
#[derive(Debug, Default, Clone, Copy)]
pub struct XaiProvider;

impl ProviderSpec for XaiProvider {
    fn id(&self) -> &'static str {
        "xai"
    }
    fn detect_request(&self, path: &str, _headers: &HeaderMap, body: &Value) -> bool {
        (path.contains("/v1/chat/completions") || path.contains("/v1/responses"))
            && body
                .get("model")
                .and_then(Value::as_str)
                .is_some_and(|m| m.to_ascii_lowercase().starts_with("grok-"))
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
        Some(3600)
    }
    fn cache_breakpoints(
        &self,
        _body: &Value,
        _segments: &[PrefixSegment],
    ) -> Vec<CacheBreakpoint> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn detects_grok_routes() {
        assert!(XaiProvider.detect_request(
            "/v1/chat/completions",
            &HeaderMap::new(),
            &json!({"model":"grok-4"})
        ));
        assert!(!XaiProvider.detect_request(
            "/v1/chat/completions",
            &HeaderMap::new(),
            &json!({"model":"gpt-4o"})
        ));
    }
}
