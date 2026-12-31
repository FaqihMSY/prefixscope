use serde::{Deserialize, Serialize};

/// Per-million-token pricing table entry for a model family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
    /// Model prefix/pattern matched case-insensitively (e.g. "claude-sonnet-4-5", "gpt-4o").
    pub model_pattern: String,
    /// Canonical provider id ("anthropic", "openai", "gemini", "deepseek", "vllm").
    pub provider: String,
    /// Standard uncached input token price in USD per 1M tokens.
    pub input_per_million_usd: f64,
    /// Cache-read (hit) input token price in USD per 1M tokens.
    pub cache_read_per_million_usd: f64,
    /// Cache-write (miss/creation, default TTL) input token price in USD per 1M tokens.
    pub cache_write_per_million_usd: f64,
    /// Optional 1-hour TTL cache-write price (e.g. Anthropic 2.0x tier) in USD per 1M tokens.
    #[serde(default)]
    pub cache_write_1h_per_million_usd: Option<f64>,
    /// Output token price in USD per 1M tokens.
    pub output_per_million_usd: f64,
}

impl ModelPricing {
    /// Zero-cost pricing used for local self-hosted inference (vLLM / SGLang).
    #[must_use]
    pub fn local_free(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            model_pattern: model.into(),
            provider: provider.into(),
            input_per_million_usd: 0.0,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            cache_write_1h_per_million_usd: None,
            output_per_million_usd: 0.0,
        }
    }

    /// Returns the effective per-million-token cost of a cache write given an optional TTL.
    #[must_use]
    pub fn effective_cache_write_price(&self, ttl_seconds: Option<u64>) -> f64 {
        if ttl_seconds.is_some_and(|ttl| ttl >= 3600) {
            self.cache_write_1h_per_million_usd
                .unwrap_or(self.cache_write_per_million_usd)
        } else {
            self.cache_write_per_million_usd
        }
    }
}

/// Built-in model pricing registry covering Anthropic, OpenAI, Gemini, DeepSeek, and local vLLM/SGLang.
#[derive(Debug, Clone)]
pub struct PricingTable {
    entries: Vec<ModelPricing>,
}

impl Default for PricingTable {
    fn default() -> Self {
        Self::builtin()
    }
}

impl PricingTable {
    /// Creates the default pricing table with current Anthropic, OpenAI, Gemini, DeepSeek, and vLLM models.
    #[must_use]
    pub fn builtin() -> Self {
        let mut entries = vec![
            // --- Anthropic Claude 5 / 4.5 / 4 / 3.5 ---
            anthropic("claude-opus-5", 15.0, 75.0),
            anthropic("claude-5-opus", 15.0, 75.0),
            anthropic("claude-sonnet-5", 3.0, 15.0),
            anthropic("claude-5-sonnet", 3.0, 15.0),
            anthropic("claude-haiku-5", 1.0, 5.0),
            anthropic("claude-5-haiku", 1.0, 5.0),
            anthropic("claude-opus-4-6", 5.0, 25.0),
            anthropic("claude-opus-4-5", 5.0, 25.0),
            anthropic("claude-opus-4", 15.0, 75.0),
            anthropic("claude-4-opus", 15.0, 75.0),
            anthropic("claude-sonnet-4-5", 3.0, 15.0),
            anthropic("claude-sonnet-4", 3.0, 15.0),
            anthropic("claude-4-sonnet", 3.0, 15.0),
            anthropic("claude-haiku-4-5", 1.0, 5.0),
            anthropic("claude-haiku-4", 1.0, 5.0),
            anthropic("claude-4-haiku", 1.0, 5.0),
            anthropic("claude-3-5-sonnet", 3.0, 15.0),
            anthropic("claude-3.5-sonnet", 3.0, 15.0),
            anthropic("claude-3-5-haiku", 0.80, 4.0),
            anthropic("claude-3.5-haiku", 0.80, 4.0),
            // --- OpenAI GPT-5 / GPT-4.1 / GPT-4o / o3 ---
            openai("gpt-5-mini", 0.25, 0.025, 2.0),
            openai("gpt-5-nano", 0.05, 0.005, 0.40),
            openai("gpt-5", 1.25, 0.125, 10.0),
            openai("gpt-4.1-mini", 0.40, 0.10, 1.60),
            openai("gpt-4.1-nano", 0.10, 0.025, 0.40),
            openai("gpt-4.1", 2.00, 0.50, 8.00),
            openai("gpt-4o-mini", 0.15, 0.075, 0.60),
            openai("gpt-4o", 2.50, 1.25, 10.00),
            openai("o3-mini", 1.10, 0.55, 4.40),
            openai("o3-pro", 20.00, 10.00, 80.00),
            openai("o3", 2.00, 0.50, 8.00),
            // --- Google Gemini 4 / 3 / 2.5 ---
            gemini("gemini-4-pro", 1.25, 0.125, 10.00),
            gemini("gemini-4.0-pro", 1.25, 0.125, 10.00),
            gemini("gemini-4-flash", 0.15, 0.015, 0.60),
            gemini("gemini-4.0-flash", 0.15, 0.015, 0.60),
            gemini("gemini-3-pro", 1.25, 0.125, 10.00),
            gemini("gemini-3.0-pro", 1.25, 0.125, 10.00),
            gemini("gemini-3-flash", 0.15, 0.015, 0.60),
            gemini("gemini-3.0-flash", 0.15, 0.015, 0.60),
            gemini("gemini-2.5-pro", 1.25, 0.3125, 10.00),
            gemini("gemini-2.5-flash-lite", 0.10, 0.025, 0.40),
            gemini("gemini-2.5-flash", 0.30, 0.075, 2.50),
            // --- DeepSeek V4 / V3 / R1 ---
            deepseek("deepseek-v4", 0.27, 0.07, 1.10),
            deepseek("deepseek-chat-v4", 0.27, 0.07, 1.10),
            deepseek("deepseek-v3", 0.27, 0.07, 1.10),
            deepseek("deepseek-chat", 0.27, 0.07, 1.10),
            deepseek("deepseek-r1", 0.55, 0.14, 2.19),
            deepseek("deepseek-reasoner", 0.55, 0.14, 2.19),
            // --- Native OpenAI-compatible and managed-provider routes ---
            provider_pricing("xai", "grok-4", 3.0, 0.75, 15.0),
            provider_pricing("xai", "grok-3", 3.0, 0.75, 15.0),
            provider_pricing("dashscope", "qwen-max", 1.60, 0.40, 6.40),
            provider_pricing("dashscope", "qwen-plus", 0.80, 0.20, 2.00),
            provider_pricing("dashscope", "kimi", 0.60, 0.10, 2.50),
            provider_pricing("bedrock", "amazon.nova", 0.80, 0.08, 3.20),
            provider_pricing("bedrock", "anthropic.claude", 3.00, 0.30, 15.00),
            provider_pricing("azure-openai", "gpt-4o", 2.50, 1.25, 10.00),
        ];

        // Sort longest pattern first so specific variants (e.g. `gpt-4o-mini`, `claude-opus-4-5`)
        // always take precedence over shorter family prefixes (`gpt-4o`, `claude-opus-4`).
        entries.sort_by_key(|a| std::cmp::Reverse(a.model_pattern.len()));
        Self { entries }
    }

    /// Registers a custom pricing entry (takes precedence over shorter patterns).
    pub fn register(&mut self, pricing: ModelPricing) {
        self.entries.push(pricing);
        self.entries
            .sort_by_key(|a| std::cmp::Reverse(a.model_pattern.len()));
    }

    /// Looks up pricing for `(provider, model)`.
    /// Local providers (`vllm`, `sglang`) always default to `$0.0` while preserving token metrics.
    #[must_use]
    pub fn lookup(&self, provider: &str, model: &str) -> ModelPricing {
        let provider_lc = provider.to_ascii_lowercase();
        let model_lc = normalize_model_name(model);

        if provider_lc == "vllm"
            || provider_lc == "sglang"
            || model_lc.starts_with("vllm/")
            || model_lc.starts_with("sglang/")
            || model_lc.starts_with("local/")
        {
            return ModelPricing::local_free(provider_lc, model);
        }

        if let Some(found) = self
            .entries
            .iter()
            .find(|e| pattern_matches_model(&model_lc, &e.model_pattern))
        {
            return found.clone();
        }

        ModelPricing::local_free(provider_lc, model)
    }

    /// Returns all registered pricing entries.
    #[must_use]
    pub fn entries(&self) -> &[ModelPricing] {
        &self.entries
    }
}

/// Matches `pattern` inside `model` strictly on word/delimiter boundaries so short patterns
/// like `"o3"` match `"o3"`, `"o3-2025-04-16"`, or `"azure:o3-high"` without falsely matching
/// unrelated names like `"demo3"` or `"llama-o3bit"`.
fn pattern_matches_model(model: &str, pattern: &str) -> bool {
    if pattern.is_empty() || model.len() < pattern.len() {
        return false;
    }
    let bytes = model.as_bytes();
    let pat_len = pattern.len();
    let mut search_from = 0usize;

    while let Some(rel) = model[search_from..].find(pattern) {
        let start = search_from + rel;
        let end = start + pat_len;
        let before_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        search_from = crate::tokenizer::ceil_char_boundary(model, start.saturating_add(1));
    }
    false
}

fn normalize_model_name(model: &str) -> String {
    let lower = model.trim().to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("models/")
        .or_else(|| lower.strip_prefix("anthropic/"))
        .or_else(|| lower.strip_prefix("openai/"))
        .or_else(|| lower.strip_prefix("google/"))
        .or_else(|| lower.strip_prefix("deepseek/"))
        .unwrap_or(&lower);
    stripped.to_string()
}

fn anthropic(pattern: &str, input: f64, output: f64) -> ModelPricing {
    ModelPricing {
        model_pattern: pattern.to_string(),
        provider: "anthropic".to_string(),
        input_per_million_usd: input,
        cache_read_per_million_usd: input * 0.10,
        cache_write_per_million_usd: input * 1.25,
        cache_write_1h_per_million_usd: Some(input * 2.0),
        output_per_million_usd: output,
    }
}

fn openai(pattern: &str, input: f64, cache_read: f64, output: f64) -> ModelPricing {
    ModelPricing {
        model_pattern: pattern.to_string(),
        provider: "openai".to_string(),
        input_per_million_usd: input,
        cache_read_per_million_usd: cache_read,
        cache_write_per_million_usd: input,
        cache_write_1h_per_million_usd: None,
        output_per_million_usd: output,
    }
}

fn gemini(pattern: &str, input: f64, cache_read: f64, output: f64) -> ModelPricing {
    ModelPricing {
        model_pattern: pattern.to_string(),
        provider: "gemini".to_string(),
        input_per_million_usd: input,
        cache_read_per_million_usd: cache_read,
        cache_write_per_million_usd: input,
        cache_write_1h_per_million_usd: None,
        output_per_million_usd: output,
    }
}

fn deepseek(pattern: &str, input: f64, cache_read: f64, output: f64) -> ModelPricing {
    ModelPricing {
        model_pattern: pattern.to_string(),
        provider: "deepseek".to_string(),
        input_per_million_usd: input,
        cache_read_per_million_usd: cache_read,
        cache_write_per_million_usd: input,
        cache_write_1h_per_million_usd: None,
        output_per_million_usd: output,
    }
}

fn provider_pricing(
    provider: &str,
    pattern: &str,
    input: f64,
    cache_read: f64,
    output: f64,
) -> ModelPricing {
    ModelPricing {
        model_pattern: pattern.to_string(),
        provider: provider.to_string(),
        input_per_million_usd: input,
        cache_read_per_million_usd: cache_read,
        cache_write_per_million_usd: input,
        cache_write_1h_per_million_usd: None,
        output_per_million_usd: output,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_specific_variants_across_all_providers() {
        let table = PricingTable::builtin();

        let sonnet = table.lookup("anthropic", "claude-sonnet-4-5-20250929");
        assert!((sonnet.input_per_million_usd - 3.0).abs() < f64::EPSILON);
        assert!((sonnet.cache_read_per_million_usd - 0.30).abs() < 1e-9);
        assert!((sonnet.cache_write_per_million_usd - 3.75).abs() < 1e-9);

        let opus_45 = table.lookup("anthropic", "claude-opus-4-5");
        assert!((opus_45.input_per_million_usd - 5.0).abs() < f64::EPSILON);

        let gpt4o_mini = table.lookup("openai", "gpt-4o-mini-2024-07-18");
        assert!((gpt4o_mini.input_per_million_usd - 0.15).abs() < f64::EPSILON);

        let gpt5 = table.lookup("openai", "gpt-5");
        assert!((gpt5.cache_read_per_million_usd - 0.125).abs() < 1e-9);

        let gem = table.lookup("gemini", "models/gemini-2.5-pro");
        assert!((gem.input_per_million_usd - 1.25).abs() < f64::EPSILON);

        let ds = table.lookup("openai", "deepseek/deepseek-v3");
        assert!((ds.cache_read_per_million_usd - 0.07).abs() < 1e-9);

        let local = table.lookup("vllm", "Qwen/Qwen3-32B");
        assert!((local.input_per_million_usd - 0.0).abs() < f64::EPSILON);
        assert!((local.cache_read_per_million_usd - 0.0).abs() < f64::EPSILON);
    }
}
