use crate::{
    ChatMessage, ChatModel, ChatRequest, ChatRole, SemanticModel, StructuredRequest, TokenUsage,
    ToolCall, ToolChatRequest, ToolChatResponse, ToolDefinition,
};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    Anthropic,
    Gemini,
    OpenAi,
    OpenRouter,
    Ollama,
}

impl ProviderKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::OpenAi => "openai",
            Self::OpenRouter => "openrouter",
            Self::Ollama => "ollama",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "anthropic" => Ok(Self::Anthropic),
            "gemini" | "google" => Ok(Self::Gemini),
            "openai" => Ok(Self::OpenAi),
            "openrouter" => Ok(Self::OpenRouter),
            "ollama" => Ok(Self::Ollama),
            other => bail!("unknown provider '{other}'"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub provider: ProviderKind,
    pub model: String,
}

impl ModelSpec {
    /// Parses `provider::model` or infers provider from bare model prefixes
    /// (`claude*`, `gemini*`, `gpt*`/`o1*`/`o3*`/`o4*`).
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("model spec cannot be empty");
        }
        if let Some((prov, model)) = trimmed.split_once("::") {
            let provider = ProviderKind::parse(prov)?;
            let model = model.trim();
            if model.is_empty() {
                bail!("model name missing in spec '{trimmed}'");
            }
            return Ok(Self {
                provider,
                model: model.to_string(),
            });
        }
        let lower = trimmed.to_ascii_lowercase();
        let provider = if lower.starts_with("claude") {
            ProviderKind::Anthropic
        } else if lower.starts_with("gemini") {
            ProviderKind::Gemini
        } else if lower.starts_with("gpt")
            || lower.starts_with("o1")
            || lower.starts_with("o3")
            || lower.starts_with("o4")
        {
            ProviderKind::OpenAi
        } else {
            bail!(
                "cannot infer provider from model '{trimmed}'; use 'provider::model' syntax (e.g. ollama::{trimmed})"
            );
        };
        Ok(Self {
            provider,
            model: trimmed.to_string(),
        })
    }

    pub fn canonical(&self) -> String {
        format!("{}::{}", self.provider.as_str(), self.model)
    }
}

#[derive(Debug, Clone)]
pub struct ProviderConfig {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub omit_temperature: bool,
    pub max_retries: usize,
    pub timeout: Duration,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: None,
            omit_temperature: false,
            max_retries: 2,
            timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProviderModel {
    spec: ModelSpec,
    config: ProviderConfig,
    client: Client,
}

impl ProviderModel {
    pub fn new(spec: ModelSpec, config: ProviderConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .context("building reqwest client")?;
        Ok(Self {
            spec,
            config,
            client,
        })
    }

    /// Resolves provider credentials from standard environment variables matching `commit-untangle-llm`.
    pub fn from_env(spec: ModelSpec) -> Result<Self> {
        let (api_key, base_url) = match spec.provider {
            ProviderKind::Anthropic => (
                std::env::var("ANTHROPIC_API_KEY").ok(),
                std::env::var("ANTHROPIC_BASE_URL").ok(),
            ),
            ProviderKind::Gemini => (
                std::env::var("GEMINI_API_KEY")
                    .ok()
                    .or_else(|| std::env::var("GOOGLE_API_KEY").ok()),
                std::env::var("GEMINI_BASE_URL").ok(),
            ),
            ProviderKind::OpenAi => (
                std::env::var("OPENAI_API_KEY").ok(),
                std::env::var("OPENAI_BASE_URL").ok(),
            ),
            ProviderKind::OpenRouter => (
                std::env::var("OPENROUTER_API_KEY").ok(),
                std::env::var("OPENROUTER_BASE_URL").ok(),
            ),
            ProviderKind::Ollama => (None, std::env::var("OLLAMA_HOST").ok()),
        };
        Self::new(
            spec,
            ProviderConfig {
                api_key,
                base_url,
                ..Default::default()
            },
        )
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn require_key(&self) -> Result<&str> {
        self.config.api_key.as_deref().ok_or_else(|| {
            anyhow!(
                "missing API key for provider '{}' (model '{}')",
                self.spec.provider.as_str(),
                self.spec.model
            )
        })
    }

    async fn send_with_retry<F, Fut>(&self, mut make_req: F) -> Result<Value>
    where
        F: FnMut(bool) -> Fut,
        Fut: std::future::Future<Output = Result<(reqwest::StatusCode, String)>>,
    {
        let mut omit_temp = self.config.omit_temperature;
        let mut attempt = 0usize;
        loop {
            let (status, body) = make_req(omit_temp).await?;
            if status.is_success() {
                return serde_json::from_str(&body)
                    .with_context(|| format!("invalid JSON from provider: {body}"));
            }
            // Automatic temperature omission fallback for reasoning models that reject `temperature`.
            if !omit_temp
                && status.as_u16() == 400
                && body.to_ascii_lowercase().contains("temperature")
            {
                omit_temp = true;
                continue;
            }
            let retryable = status.as_u16() == 429 || status.is_server_error();
            if retryable && attempt < self.config.max_retries {
                attempt += 1;
                let backoff = Duration::from_millis(300 * (1u64 << attempt));
                tokio::time::sleep(backoff).await;
                continue;
            }
            bail!(
                "provider {} returned HTTP {}: {}",
                self.spec.provider.as_str(),
                status.as_u16(),
                body
            );
        }
    }

    async fn call_anthropic(&self, req: &ToolChatRequest) -> Result<ToolChatResponse> {
        let api_key = self.require_key()?.to_string();
        let base = self
            .config
            .base_url
            .as_deref()
            .unwrap_or("https://api.anthropic.com")
            .trim_end_matches('/');
        let url = format!("{base}/v1/messages");

        let mut system_parts = Vec::new();
        let mut messages = Vec::new();
        for msg in &req.messages {
            match msg.role {
                ChatRole::System => system_parts.push(msg.content.clone()),
                ChatRole::User => {
                    messages.push(json!({ "role": "user", "content": msg.content }));
                }
                ChatRole::Assistant => {
                    if msg.tool_calls.is_empty() {
                        messages.push(json!({ "role": "assistant", "content": msg.content }));
                    } else {
                        let mut blocks = Vec::new();
                        if !msg.content.is_empty() {
                            blocks.push(json!({ "type": "text", "text": msg.content }));
                        }
                        for tc in &msg.tool_calls {
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }));
                        }
                        messages.push(json!({ "role": "assistant", "content": blocks }));
                    }
                }
                ChatRole::Tool => {
                    let id = msg.tool_call_id.as_deref().unwrap_or("tool_call");
                    messages.push(json!({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": id,
                            "content": msg.content,
                        }]
                    }));
                }
            }
        }

        let tools_json: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                })
            })
            .collect();

        let system_text = system_parts.join("\n\n");
        let resp = self
            .send_with_retry(|omit_temp| {
                let mut payload = json!({
                    "model": self.spec.model,
                    "max_tokens": req.max_tokens.unwrap_or(4096),
                    "messages": messages,
                });
                if !system_text.is_empty() {
                    if req.cache_prefix_hint {
                        payload["system"] = json!([{
                            "type": "text",
                            "text": system_text,
                            "cache_control": { "type": "ephemeral" }
                        }]);
                    } else {
                        payload["system"] = json!(system_text);
                    }
                }
                if !tools_json.is_empty() {
                    payload["tools"] = json!(tools_json);
                }
                if !omit_temp {
                    if let Some(t) = req.temperature {
                        payload["temperature"] = json!(t);
                    }
                }
                let client = self.client.clone();
                let url = url.clone();
                let api_key = api_key.clone();
                async move {
                    let r = client
                        .post(&url)
                        .header("x-api-key", api_key)
                        .header("anthropic-version", "2023-06-01")
                        .json(&payload)
                        .send()
                        .await?;
                    let status = r.status();
                    let text = r.text().await?;
                    Ok((status, text))
                }
            })
            .await?;

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        if let Some(blocks) = resp.get("content").and_then(|v| v.as_array()) {
            for b in blocks {
                match b.get("type").and_then(|v| v.as_str()) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                            text_parts.push(t.to_string());
                        }
                    }
                    Some("tool_use") => {
                        let id = b
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("tc")
                            .to_string();
                        let name = b
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                        tool_calls.push(ToolCall {
                            id,
                            name,
                            arguments: input,
                        });
                    }
                    _ => {}
                }
            }
        }
        let usage = TokenUsage {
            input_tokens: resp
                .pointer("/usage/input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            output_tokens: resp
                .pointer("/usage/output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            cached_input_tokens: resp
                .pointer("/usage/cache_read_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        };
        let content = if text_parts.is_empty() {
            None
        } else {
            Some(text_parts.join("\n"))
        };
        Ok(ToolChatResponse {
            content,
            tool_calls,
            usage,
            stop_reason: resp
                .get("stop_reason")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
        })
    }

    async fn call_openai_compat(
        &self,
        req: &ToolChatRequest,
        default_base: &str,
        require_auth: bool,
    ) -> Result<ToolChatResponse> {
        let api_key = if require_auth {
            Some(self.require_key()?.to_string())
        } else {
            self.config.api_key.clone()
        };
        let base = self
            .config
            .base_url
            .as_deref()
            .unwrap_or(default_base)
            .trim_end_matches('/');
        let url = format!("{base}/v1/chat/completions");

        let messages: Vec<Value> = req
            .messages
            .iter()
            .map(|m| match m.role {
                ChatRole::System => json!({ "role": "system", "content": m.content }),
                ChatRole::User => json!({ "role": "user", "content": m.content }),
                ChatRole::Assistant => {
                    if m.tool_calls.is_empty() {
                        json!({ "role": "assistant", "content": m.content })
                    } else {
                        let tcs: Vec<Value> = m
                            .tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                                    }
                                })
                            })
                            .collect();
                        json!({
                            "role": "assistant",
                            "content": if m.content.is_empty() { Value::Null } else { json!(m.content) },
                            "tool_calls": tcs,
                        })
                    }
                }
                ChatRole::Tool => json!({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id.as_deref().unwrap_or("tool_call"),
                    "content": m.content,
                }),
            })
            .collect();

        let tools_json: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();

        let resp = self
            .send_with_retry(|omit_temp| {
                let mut payload = json!({
                    "model": self.spec.model,
                    "messages": messages,
                });
                if !tools_json.is_empty() {
                    payload["tools"] = json!(tools_json);
                }
                if let Some(max) = req.max_tokens {
                    payload["max_tokens"] = json!(max);
                }
                if !omit_temp {
                    if let Some(t) = req.temperature {
                        payload["temperature"] = json!(t);
                    }
                }
                if self.spec.provider == ProviderKind::Ollama {
                    if let Some(secs) = req.keep_alive_secs {
                        payload["keep_alive"] = json!(format!("{secs}s"));
                    }
                }
                let client = self.client.clone();
                let url = url.clone();
                let api_key = api_key.clone();
                async move {
                    let mut rb = client.post(&url).json(&payload);
                    if let Some(k) = api_key {
                        rb = rb.bearer_auth(k);
                    }
                    let r = rb.send().await?;
                    let status = r.status();
                    let text = r.text().await?;
                    Ok((status, text))
                }
            })
            .await?;

        let choice = resp
            .pointer("/choices/0")
            .ok_or_else(|| anyhow!("missing choices[0] in OpenAI-compatible response"))?;
        let msg = choice
            .get("message")
            .ok_or_else(|| anyhow!("missing message in choices[0]"))?;
        let content = msg
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());

        let mut tool_calls = Vec::new();
        if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tc")
                    .to_string();
                let name = tc
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let raw_args = tc
                    .pointer("/function/arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let arguments = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
                tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }

        let usage = TokenUsage {
            input_tokens: resp
                .pointer("/usage/prompt_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            output_tokens: resp
                .pointer("/usage/completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            cached_input_tokens: resp
                .pointer("/usage/prompt_tokens_details/cached_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        };
        Ok(ToolChatResponse {
            content,
            tool_calls,
            usage,
            stop_reason: choice
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
        })
    }

    async fn call_gemini(&self, req: &ToolChatRequest) -> Result<ToolChatResponse> {
        let api_key = self.require_key()?.to_string();
        let base = self
            .config
            .base_url
            .as_deref()
            .unwrap_or("https://generativelanguage.googleapis.com")
            .trim_end_matches('/');
        let url = format!(
            "{base}/v1beta/models/{}:generateContent?key={api_key}",
            self.spec.model
        );

        let mut system_parts = Vec::new();
        let mut contents = Vec::new();
        for m in &req.messages {
            match m.role {
                ChatRole::System => system_parts.push(m.content.clone()),
                ChatRole::User => contents.push(json!({
                    "role": "user",
                    "parts": [{ "text": m.content }]
                })),
                ChatRole::Assistant => {
                    let mut parts = Vec::new();
                    if !m.content.is_empty() {
                        parts.push(json!({ "text": m.content }));
                    }
                    for tc in &m.tool_calls {
                        parts.push(json!({
                            "functionCall": { "name": tc.name, "args": tc.arguments }
                        }));
                    }
                    contents.push(json!({ "role": "model", "parts": parts }));
                }
                ChatRole::Tool => {
                    let fn_name = m.name.as_deref().unwrap_or("tool");
                    let parsed: Value = serde_json::from_str(&m.content)
                        .unwrap_or_else(|_| json!({ "output": m.content }));
                    contents.push(json!({
                        "role": "user",
                        "parts": [{
                            "functionResponse": {
                                "name": fn_name,
                                "response": parsed
                            }
                        }]
                    }));
                }
            }
        }

        let decls: Vec<Value> = req
            .tools
            .iter()
            .map(|t: &ToolDefinition| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                })
            })
            .collect();

        let system_text = system_parts.join("\n\n");
        let resp = self
            .send_with_retry(|omit_temp| {
                let mut payload = json!({ "contents": contents });
                if !system_text.is_empty() {
                    payload["systemInstruction"] = json!({ "parts": [{ "text": system_text }] });
                }
                if !decls.is_empty() {
                    payload["tools"] = json!([{ "functionDeclarations": decls }]);
                }
                let mut gen_cfg = serde_json::Map::new();
                if let Some(max) = req.max_tokens {
                    gen_cfg.insert("maxOutputTokens".into(), json!(max));
                }
                if !omit_temp {
                    if let Some(t) = req.temperature {
                        gen_cfg.insert("temperature".into(), json!(t));
                    }
                }
                if !gen_cfg.is_empty() {
                    payload["generationConfig"] = Value::Object(gen_cfg);
                }
                let client = self.client.clone();
                let url = url.clone();
                async move {
                    let r = client.post(&url).json(&payload).send().await?;
                    let status = r.status();
                    let text = r.text().await?;
                    Ok((status, text))
                }
            })
            .await?;

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        if let Some(parts) = resp
            .pointer("/candidates/0/content/parts")
            .and_then(|v| v.as_array())
        {
            for (idx, p) in parts.iter().enumerate() {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    text_parts.push(t.to_string());
                }
                if let Some(fc) = p.get("functionCall") {
                    let name = fc
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    tool_calls.push(ToolCall {
                        id: format!("gemini_call_{idx}"),
                        name,
                        arguments: args,
                    });
                }
            }
        }
        let usage = TokenUsage {
            input_tokens: resp
                .pointer("/usageMetadata/promptTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            output_tokens: resp
                .pointer("/usageMetadata/candidatesTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            cached_input_tokens: resp
                .pointer("/usageMetadata/cachedContentTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        };
        Ok(ToolChatResponse {
            content: if text_parts.is_empty() {
                None
            } else {
                Some(text_parts.join("\n"))
            },
            tool_calls,
            usage,
            stop_reason: resp
                .pointer("/candidates/0/finishReason")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
        })
    }
}

#[async_trait]
impl ChatModel for ProviderModel {
    async fn chat(&self, req: ChatRequest) -> Result<String> {
        let resp = self
            .chat_with_tools(ToolChatRequest {
                task: req.task,
                messages: req.messages,
                tools: Vec::new(),
                temperature: req.temperature,
                max_tokens: req.max_tokens,
                cache_prefix_hint: false,
                keep_alive_secs: None,
            })
            .await?;
        Ok(resp.content.unwrap_or_default())
    }

    async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
        match self.spec.provider {
            ProviderKind::Anthropic => self.call_anthropic(&req).await,
            ProviderKind::Gemini => self.call_gemini(&req).await,
            ProviderKind::OpenAi => {
                self.call_openai_compat(&req, "https://api.openai.com", true)
                    .await
            }
            ProviderKind::OpenRouter => {
                self.call_openai_compat(&req, "https://openrouter.ai/api", true)
                    .await
            }
            ProviderKind::Ollama => {
                self.call_openai_compat(&req, "http://127.0.0.1:11434", false)
                    .await
            }
        }
    }
}

#[async_trait]
impl SemanticModel for ProviderModel {
    async fn generate_json(&self, req: StructuredRequest) -> Result<Value> {
        let prompt = format!(
            "{}\n\nReturn ONLY a JSON object conforming to this JSON Schema:\n```json\n{}\n```",
            req.user_prompt,
            serde_json::to_string_pretty(&req.schema).unwrap_or_default()
        );
        let text = self
            .chat(ChatRequest {
                task: req.task,
                messages: vec![
                    ChatMessage::system(req.system_prompt),
                    ChatMessage::user(prompt),
                ],
                temperature: req.temperature,
                max_tokens: req.max_tokens,
            })
            .await?;
        extract_json_value(&text)
    }
}

/// Strips markdown code fences and extracts the outermost JSON object or array.
pub fn extract_json_value(raw: &str) -> Result<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(v);
    }
    let unfenced = if let Some(start) = trimmed.find("```") {
        let rest = &trimmed[start + 3..];
        let after_lang = rest
            .find('\n')
            .map(|idx| &rest[idx + 1..])
            .unwrap_or(rest);
        if let Some(end) = after_lang.rfind("```") {
            after_lang[..end].trim()
        } else {
            after_lang.trim()
        }
    } else {
        trimmed
    };
    if let Ok(v) = serde_json::from_str::<Value>(unfenced) {
        return Ok(v);
    }
    let obj_start = unfenced.find('{');
    let obj_end = unfenced.rfind('}');
    if let (Some(s), Some(e)) = (obj_start, obj_end) {
        if s <= e {
            if let Ok(v) = serde_json::from_str::<Value>(&unfenced[s..=e]) {
                return Ok(v);
            }
        }
    }
    bail!("could not extract valid JSON value from model output")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_spec_parses_explicit_and_inferred() {
        let a = ModelSpec::parse("anthropic::claude-sonnet-4-5").unwrap();
        assert_eq!(a.provider, ProviderKind::Anthropic);
        assert_eq!(a.model, "claude-sonnet-4-5");

        let b = ModelSpec::parse("claude-3-7-sonnet").unwrap();
        assert_eq!(b.provider, ProviderKind::Anthropic);

        let c = ModelSpec::parse("gemini-2.5-pro").unwrap();
        assert_eq!(c.provider, ProviderKind::Gemini);

        let d = ModelSpec::parse("gpt-4.1").unwrap();
        assert_eq!(d.provider, ProviderKind::OpenAi);

        let e = ModelSpec::parse("o3-mini").unwrap();
        assert_eq!(e.provider, ProviderKind::OpenAi);

        let f = ModelSpec::parse("ollama::qwen2.5:14b").unwrap();
        assert_eq!(f.provider, ProviderKind::Ollama);
        assert_eq!(f.canonical(), "ollama::qwen2.5:14b");
    }

    #[test]
    fn extract_json_handles_fences_and_prose() {
        let v = extract_json_value("Here is the JSON:\n```json\n{\"ok\": true}\n```\nDone.")
            .unwrap();
        assert_eq!(v, json!({"ok": true}));
    }
}
