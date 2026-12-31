use chrono::{DateTime, Utc};
use http::HeaderMap;
use prefixscope_core::NormalizedTurn;
use serde_json::Value;

use crate::{
    AnthropicProvider, AzureOpenAiProvider, BedrockProvider, DashscopeProvider, DeepSeekProvider,
    GeminiProvider, OpenAiProvider, ProviderSpec, VllmProvider, XaiProvider,
    extract_model_from_path,
};

/// Registry of supported LLM providers for wire detection and lookup by id.
pub struct ProviderRegistry {
    providers: Vec<Box<dyn ProviderSpec>>,
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::default_registry()
    }
}

impl ProviderRegistry {
    /// Creates an empty provider registry.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            providers: Vec::new(),
        }
    }

    /// Creates the built-in registry with Anthropic, Gemini, vLLM/SGLang (default 16-token KV page), and OpenAI.
    /// Specific wire formats (Anthropic, Gemini, vLLM hints) are evaluated before generic OpenAI.
    #[must_use]
    pub fn default_registry() -> Self {
        Self::with_kv_block_size(16)
    }

    /// Creates the built-in registry with a custom vLLM/SGLang KV-cache page block size.
    #[must_use]
    pub fn with_kv_block_size(kv_block_size: u64) -> Self {
        let mut reg = Self::empty();
        reg.register(Box::new(AnthropicProvider));
        reg.register(Box::new(GeminiProvider));
        reg.register(Box::new(BedrockProvider));
        reg.register(Box::new(DeepSeekProvider));
        reg.register(Box::new(DashscopeProvider));
        reg.register(Box::new(XaiProvider));
        reg.register(Box::new(AzureOpenAiProvider));
        reg.register(Box::new(VllmProvider::new(kv_block_size)));
        reg.register(Box::new(OpenAiProvider));
        reg
    }

    /// Appends a custom provider to the registry.
    pub fn register(&mut self, provider: Box<dyn ProviderSpec>) {
        self.providers.push(provider);
    }

    /// Looks up a provider by id (supports `"sglang"` as an alias for `"vllm"` and `"deepseek"` as `"openai"`).
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&dyn ProviderSpec> {
        let target = match id.to_ascii_lowercase().as_str() {
            "sglang" => "vllm",
            _ => id,
        };
        self.providers
            .iter()
            .find(|p| p.id().eq_ignore_ascii_case(target))
            .map(Box::as_ref)
    }

    /// Detects the matching provider for an incoming HTTP request.
    #[must_use]
    pub fn detect(
        &self,
        path: &str,
        headers: &HeaderMap,
        body: &Value,
    ) -> Option<&dyn ProviderSpec> {
        self.providers
            .iter()
            .find(|p| p.detect_request(path, headers, body))
            .map(Box::as_ref)
    }

    /// Lists all registered provider ids.
    #[must_use]
    pub fn ids(&self) -> Vec<&'static str> {
        self.providers.iter().map(|p| p.id()).collect()
    }
}

/// Convenience helper that builds a `NormalizedTurn` using a `ProviderSpec`.
#[must_use]
pub fn build_normalized_turn(
    provider: &dyn ProviderSpec,
    turn_index: usize,
    session_id: impl Into<String>,
    timestamp: DateTime<Utc>,
    request_body: &Value,
    response_bytes: Option<&[u8]>,
    include_raw_request: bool,
) -> NormalizedTurn {
    build_normalized_turn_with_path(
        provider,
        turn_index,
        session_id,
        timestamp,
        None,
        request_body,
        response_bytes,
        include_raw_request,
    )
}

/// Builds a `NormalizedTurn` using a `ProviderSpec` and optional HTTP request `path`
/// (allowing Gemini REST URLs `/models/<model>:` to populate `model` when omitted from body).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_normalized_turn_with_path(
    provider: &dyn ProviderSpec,
    turn_index: usize,
    session_id: impl Into<String>,
    timestamp: DateTime<Utc>,
    path: Option<&str>,
    request_body: &Value,
    response_bytes: Option<&[u8]>,
    include_raw_request: bool,
) -> NormalizedTurn {
    let model = request_body
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| !m.trim().is_empty())
        .map(str::to_string)
        .or_else(|| path.and_then(extract_model_from_path))
        .unwrap_or_else(|| "unknown".to_string());
    let segments = provider.extract_prefix_segments(request_body);
    let cache_breakpoints = provider.cache_breakpoints(request_body, &segments);
    let ttl_seconds = provider.ttl_seconds(request_body);
    let usage = response_bytes.and_then(|bytes| provider.extract_usage(bytes));

    NormalizedTurn {
        turn_index,
        session_id: session_id.into(),
        provider: provider.id().to_string(),
        model,
        timestamp,
        segments,
        cache_breakpoints,
        ttl_seconds,
        usage,
        raw_request: include_raw_request.then(|| request_body.clone()),
        partial_prefix: false,
        source_file: None,
        source_line: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn registry_detects_all_four_providers_accurately() {
        let reg = ProviderRegistry::default_registry();
        let headers = HeaderMap::new();

        let anth = reg
            .detect(
                "/v1/messages",
                &headers,
                &json!({"model": "claude-sonnet-4-5"}),
            )
            .expect("anthropic");
        assert_eq!(anth.id(), "anthropic");

        let gem = reg
            .detect(
                "/v1beta/models/gemini-2.5-pro:generateContent",
                &headers,
                &json!({"contents": []}),
            )
            .expect("gemini");
        assert_eq!(gem.id(), "gemini");

        let vllm = reg
            .detect(
                "/v1/chat/completions",
                &headers,
                &json!({"model": "Qwen/Qwen3-32B", "messages": []}),
            )
            .expect("vllm");
        assert_eq!(vllm.id(), "vllm");

        let oai = reg
            .detect(
                "/v1/chat/completions",
                &headers,
                &json!({"model": "gpt-4o", "messages": []}),
            )
            .expect("openai");
        assert_eq!(oai.id(), "openai");

        assert_eq!(reg.get("sglang").map(ProviderSpec::id), Some("vllm"));
    }
}
