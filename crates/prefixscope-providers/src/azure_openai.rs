use crate::{OpenAiProvider, ProviderSpec};
use http::HeaderMap;
use prefixscope_core::{BlockAlignment, CacheBreakpoint, CacheUsage, PrefixSegment};
use serde_json::Value;

/// Azure OpenAI deployment routes, kept separate from generic OpenAI detection.
#[derive(Debug, Default, Clone, Copy)]
pub struct AzureOpenAiProvider;

impl ProviderSpec for AzureOpenAiProvider {
    fn id(&self) -> &'static str {
        "azure-openai"
    }
    fn detect_request(&self, path: &str, headers: &HeaderMap, body: &Value) -> bool {
        let route = path.contains("/openai/deployments/") && path.contains("/chat/completions")
            || path.contains("/openai/v1/responses");
        route || (headers.contains_key("api-key") && body.get("model").is_some())
    }
    fn extract_prefix_segments(&self, body: &Value) -> Vec<PrefixSegment> {
        OpenAiProvider.extract_prefix_segments(body)
    }
    fn block_alignment(&self, model: &str) -> BlockAlignment {
        OpenAiProvider.block_alignment(model)
    }
    fn extract_usage(&self, bytes: &[u8]) -> Option<CacheUsage> {
        OpenAiProvider.extract_usage(bytes)
    }
    fn ttl_seconds(&self, body: &Value) -> Option<u64> {
        OpenAiProvider.ttl_seconds(body)
    }
    fn cache_breakpoints(&self, body: &Value, segments: &[PrefixSegment]) -> Vec<CacheBreakpoint> {
        OpenAiProvider.cache_breakpoints(body, segments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderMap;
    use serde_json::json;
    #[test]
    fn detects_deployment_route() {
        let h = HeaderMap::new();
        assert!(AzureOpenAiProvider.detect_request(
            "/openai/deployments/chat/chat/completions?api-version=2024-10-21",
            &h,
            &json!({"model":"gpt-4o"})
        ));
    }
    #[test]
    fn detects_api_key() {
        let mut h = HeaderMap::new();
        h.insert("api-key", "secret".parse().unwrap());
        assert!(AzureOpenAiProvider.detect_request("/proxy", &h, &json!({"model":"gpt-4o"})));
    }
}
