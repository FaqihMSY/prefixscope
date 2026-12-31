pub mod anthropic;
pub mod azure_openai;
pub mod bedrock;
pub mod dashscope;
pub mod deepseek;
pub mod gemini;
pub mod openai;
pub mod registry;
pub mod vllm;
pub mod xai;

use http::HeaderMap;
use prefixscope_core::{BlockAlignment, CacheBreakpoint, CacheUsage, PrefixSegment};
use serde_json::Value;

pub use anthropic::AnthropicProvider;
pub use azure_openai::AzureOpenAiProvider;
pub use bedrock::BedrockProvider;
pub use dashscope::DashscopeProvider;
pub use deepseek::DeepSeekProvider;
pub use gemini::{GeminiProvider, extract_model_from_path};
pub use openai::OpenAiProvider;
pub use registry::{ProviderRegistry, build_normalized_turn, build_normalized_turn_with_path};
pub use vllm::VllmProvider;
pub use xai::XaiProvider;

/// Provider-specific KV-cache semantics for extracting prefix segments, modeling block boundaries,
/// reading explicit cache breakpoints, and parsing response usage metadata.
pub trait ProviderSpec: Send + Sync {
    /// Stable lowercase identifier (e.g. "anthropic", "openai", "gemini", "vllm").
    fn id(&self) -> &'static str;

    /// Returns true if an HTTP request matches this provider's wire format.
    fn detect_request(&self, path: &str, headers: &HeaderMap, body: &Value) -> bool;

    /// Extracts ordered KV-cache prefix segments in the exact order evaluated by this provider.
    fn extract_prefix_segments(&self, body: &Value) -> Vec<PrefixSegment>;

    /// Returns the KV-cache block alignment and breakpoint rules for `model`.
    fn block_alignment(&self, model: &str) -> BlockAlignment;

    /// Extracts normalized token & cache usage from either a JSON response body or an SSE byte stream.
    fn extract_usage(&self, response_body_or_sse: &[u8]) -> Option<CacheUsage>;

    /// Returns the effective cache TTL in seconds for `body`, if the provider uses fixed wall-clock TTL.
    fn ttl_seconds(&self, body: &Value) -> Option<u64>;

    /// Extracts explicit cache breakpoints (if any) aligned to the cumulative token offsets of `segments`.
    fn cache_breakpoints(&self, body: &Value, segments: &[PrefixSegment]) -> Vec<CacheBreakpoint>;
}

/// Parses SSE `data:` payload lines into JSON values, silently ignoring non-JSON lines and `[DONE]`.
pub(crate) fn parse_sse_json_events(bytes: &[u8]) -> Vec<Value> {
    let text = String::from_utf8_lossy(bytes);
    let mut events = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(payload) {
            events.push(val);
        }
    }
    events
}

/// Helper to read a `u64` field from a JSON object.
pub(crate) fn json_u64(obj: &Value, key: &str) -> Option<u64> {
    obj.get(key).and_then(Value::as_u64)
}
