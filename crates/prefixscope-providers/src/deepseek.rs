use http::HeaderMap;
use prefixscope_core::{BlockAlignment, CacheBreakpoint, CacheUsage, PrefixSegment};
use serde_json::Value;

use super::openai::{extract_openai_chat_segments, extract_openai_usage};
use crate::{ProviderSpec, json_u64, parse_sse_json_events};

/// DeepSeek's native OpenAI-compatible API with 64-token KV-cache pages.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeepSeekProvider;

impl ProviderSpec for DeepSeekProvider {
    fn id(&self) -> &'static str {
        "deepseek"
    }
    fn detect_request(&self, path: &str, _headers: &HeaderMap, body: &Value) -> bool {
        path.contains("/deepseek")
            || body
                .get("model")
                .and_then(Value::as_str)
                .is_some_and(|m| m.to_ascii_lowercase().starts_with("deepseek-"))
    }
    fn extract_prefix_segments(&self, body: &Value) -> Vec<PrefixSegment> {
        extract_openai_chat_segments(body)
    }
    fn block_alignment(&self, _model: &str) -> BlockAlignment {
        BlockAlignment {
            min_cacheable_tokens: 64,
            block_step_tokens: 64,
            max_breakpoints: None,
            uses_explicit_breakpoints: false,
        }
    }
    fn extract_usage(&self, bytes: &[u8]) -> Option<CacheUsage> {
        let mut values = Vec::new();
        if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
            values.push(v);
        }
        values.extend(parse_sse_json_events(bytes));
        values
            .into_iter()
            .rev()
            .find_map(parse_deepseek_usage)
            .or_else(|| extract_openai_usage(bytes))
    }
    fn ttl_seconds(&self, _body: &Value) -> Option<u64> {
        Some(300)
    }
    fn cache_breakpoints(
        &self,
        _body: &Value,
        _segments: &[PrefixSegment],
    ) -> Vec<CacheBreakpoint> {
        Vec::new()
    }
}

fn parse_deepseek_usage(value: Value) -> Option<CacheUsage> {
    let usage = value
        .get("usage")
        .or_else(|| value.get("response").and_then(|v| v.get("usage")))?;
    let total = json_u64(usage, "prompt_tokens")?;
    let read = json_u64(usage, "prompt_cache_hit_tokens")
        .or_else(|| {
            usage
                .get("prompt_tokens_details")
                .and_then(|v| json_u64(v, "cached_tokens"))
        })
        .unwrap_or(0);
    let write = json_u64(usage, "prompt_cache_miss_tokens").unwrap_or(0);
    Some(CacheUsage {
        total_input_tokens: total,
        cache_read_tokens: read.min(total),
        cache_write_tokens: write.min(total.saturating_sub(read)),
        output_tokens: json_u64(usage, "completion_tokens").unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn native_usage_hit_and_miss() {
        let u=DeepSeekProvider.extract_usage(serde_json::to_vec(&json!({"usage":{"prompt_tokens":200,"prompt_cache_hit_tokens":128,"prompt_cache_miss_tokens":72,"completion_tokens":4}})).unwrap().as_slice()).unwrap();
        assert_eq!(u.cache_read_tokens, 128);
        assert_eq!(u.cache_write_tokens, 72);
        assert_eq!(
            DeepSeekProvider
                .block_alignment("deepseek-chat")
                .block_step_tokens,
            64
        );
    }
}
