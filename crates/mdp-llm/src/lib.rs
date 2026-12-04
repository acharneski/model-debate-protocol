pub mod provider;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub use provider::{extract_json_value, ModelSpec, ProviderConfig, ProviderKind, ProviderModel};

/// Domain-agnostic semantic task identifier.
/// Preserves `InteractiveChat` and `ToolChat` for cassette compatibility with `commit-untangle-llm`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticTask {
    InteractiveChat,
    ToolChat,
    Custom(String),
}

impl SemanticTask {
    pub fn custom(name: impl Into<String>) -> Self {
        Self::Custom(name.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
            name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
            name: None,
        }
    }

    pub fn assistant_tool_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.unwrap_or_default(),
            tool_call_id: None,
            tool_calls,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: Vec::new(),
            name: Some(name.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredRequest {
    pub task: SemanticTask,
    pub system_prompt: String,
    pub user_prompt: String,
    pub schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub task: SemanticTask,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolChatRequest {
    pub task: SemanticTask,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Hint to provider adapters to enable prompt/prefix caching on stable prefixes.
    #[serde(default)]
    pub cache_prefix_hint: bool,
    /// Hint to local/session providers (e.g. Ollama `keep_alive`) for hot-context TTL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive_secs: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cached_input_tokens: u64,
}

impl TokenUsage {
    pub fn add_assign(&mut self, other: &TokenUsage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolChatResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub usage: TokenUsage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

impl ToolChatResponse {
    pub fn text(content: impl Into<String>) -> Self {
        Self {
            content: Some(content.into()),
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
            stop_reason: Some("end_turn".to_string()),
        }
    }

    pub fn with_tool_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            content,
            tool_calls,
            usage: TokenUsage::default(),
            stop_reason: Some("tool_use".to_string()),
        }
    }
}

#[async_trait]
pub trait SemanticModel: Send + Sync {
    async fn generate_json(&self, req: StructuredRequest) -> Result<Value>;

    async fn generate_typed<T: DeserializeOwned + Send>(&self, req: StructuredRequest) -> Result<T> {
        let first = self.generate_json(req.clone()).await?;
        match serde_json::from_value::<T>(first.clone()) {
            Ok(val) => Ok(val),
            Err(first_err) => {
                let mut repair_req = req;
                repair_req.user_prompt = format!(
                    "{}\n\nYour previous JSON response failed schema deserialization:\nError: {}\nPrevious output:\n{}\n\nReturn ONLY a valid JSON object matching the requested schema.",
                    repair_req.user_prompt,
                    first_err,
                    serde_json::to_string_pretty(&first).unwrap_or_default()
                );
                let second = self.generate_json(repair_req).await?;
                serde_json::from_value::<T>(second).with_context(|| {
                    format!("schema repair retry failed (initial error: {first_err})")
                })
            }
        }
    }
}

#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, req: ChatRequest) -> Result<String>;
    async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse>;
}

/// JSONL cassette record compatible with `commit-untangle-llm`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CassetteEntry {
    pub cache_key: String,
    pub task: SemanticTask,
    pub kind: CassetteKind,
    pub request: Value,
    pub response: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CassetteKind {
    StructuredJson,
    Chat,
    ToolChat,
}

pub fn cache_key(kind: CassetteKind, request: &Value) -> String {
    let mut hasher = Sha256::new();
    let kind_tag = match kind {
        CassetteKind::StructuredJson => "structured_json",
        CassetteKind::Chat => "chat",
        CassetteKind::ToolChat => "tool_chat",
    };
    hasher.update(kind_tag.as_bytes());
    hasher.update(b":");
    let canonical = serde_json::to_string(request).unwrap_or_default();
    hasher.update(canonical.as_bytes());
    hex::encode(hasher.finalize())
}

/// Decorator that records every LLM call to a JSONL cassette file.
pub struct RecordingModel<M> {
    inner: M,
    path: PathBuf,
    writer: Mutex<File>,
}

impl<M> RecordingModel<M> {
    pub fn new(inner: M, path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        if let Some(parent) = path_buf.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path_buf)
            .with_context(|| format!("opening cassette for recording: {}", path_buf.display()))?;
        Ok(Self {
            inner,
            path: path_buf,
            writer: Mutex::new(file),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn record(
        &self,
        task: SemanticTask,
        kind: CassetteKind,
        request: Value,
        response: Value,
    ) -> Result<()> {
        let entry = CassetteEntry {
            cache_key: cache_key(kind, &request),
            task,
            kind,
            request,
            response,
        };
        let line = serde_json::to_string(&entry)?;
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| anyhow!("cassette writer mutex poisoned"))?;
        writeln!(guard, "{line}")?;
        guard.flush()?;
        Ok(())
    }
}

#[async_trait]
impl<M: SemanticModel> SemanticModel for RecordingModel<M> {
    async fn generate_json(&self, req: StructuredRequest) -> Result<Value> {
        let req_val = serde_json::to_value(&req)?;
        let task = req.task.clone();
        let resp = self.inner.generate_json(req).await?;
        self.record(task, CassetteKind::StructuredJson, req_val, resp.clone())?;
        Ok(resp)
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for RecordingModel<M> {
    async fn chat(&self, req: ChatRequest) -> Result<String> {
        let req_val = serde_json::to_value(&req)?;
        let task = req.task.clone();
        let resp = self.inner.chat(req).await?;
        self.record(
            task,
            CassetteKind::Chat,
            req_val,
            Value::String(resp.clone()),
        )?;
        Ok(resp)
    }

    async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
        let req_val = serde_json::to_value(&req)?;
        let task = req.task.clone();
        let resp = self.inner.chat_with_tools(req).await?;
        self.record(
            task,
            CassetteKind::ToolChat,
            req_val,
            serde_json::to_value(&resp)?,
        )?;
        Ok(resp)
    }
}

/// Deterministic replay model backed by a JSONL cassette keyed by SHA-256 `cache_key()`.
pub struct ReplayModel {
    entries: Mutex<HashMap<String, VecDeque<CassetteEntry>>>,
}

impl ReplayModel {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("opening cassette for replay: {}", path.as_ref().display()))?;
        let reader = BufReader::new(file);
        let mut entries: HashMap<String, VecDeque<CassetteEntry>> = HashMap::new();
        for (idx, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: CassetteEntry = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid cassette JSON on line {}", idx + 1))?;
            entries
                .entry(entry.cache_key.clone())
                .or_default()
                .push_back(entry);
        }
        Ok(Self {
            entries: Mutex::new(entries),
        })
    }

    fn take(&self, kind: CassetteKind, request: &Value) -> Result<Value> {
        let key = cache_key(kind, request);
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| anyhow!("replay mutex poisoned"))?;
        let queue = guard
            .get_mut(&key)
            .ok_or_else(|| anyhow!("cassette miss for key {key} ({kind:?})"))?;
        let entry = queue
            .pop_front()
            .ok_or_else(|| anyhow!("cassette exhausted for key {key} ({kind:?})"))?;
        Ok(entry.response)
    }
}

#[async_trait]
impl SemanticModel for ReplayModel {
    async fn generate_json(&self, req: StructuredRequest) -> Result<Value> {
        let req_val = serde_json::to_value(&req)?;
        self.take(CassetteKind::StructuredJson, &req_val)
    }
}

#[async_trait]
impl ChatModel for ReplayModel {
    async fn chat(&self, req: ChatRequest) -> Result<String> {
        let req_val = serde_json::to_value(&req)?;
        let val = self.take(CassetteKind::Chat, &req_val)?;
        val.as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| anyhow!("cassette chat response was not a string"))
    }

    async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
        let req_val = serde_json::to_value(&req)?;
        let val = self.take(CassetteKind::ToolChat, &req_val)?;
        Ok(serde_json::from_value(val)?)
    }
}

type ToolChatHandler = Arc<dyn Fn(&ToolChatRequest) -> Result<ToolChatResponse> + Send + Sync>;
type ChatHandler = Arc<dyn Fn(&ChatRequest) -> Result<String> + Send + Sync>;

/// Scriptable test double supporting both queued responses and dynamic routing callbacks.
#[derive(Clone, Default)]
pub struct MockModel {
    json_queue: Arc<Mutex<VecDeque<Value>>>,
    chat_queue: Arc<Mutex<VecDeque<String>>>,
    tool_chat_queue: Arc<Mutex<VecDeque<ToolChatResponse>>>,
    tool_chat_handler: Option<ToolChatHandler>,
    chat_handler: Option<ChatHandler>,
}

impl MockModel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_tool_handler<F>(mut self, f: F) -> Self
    where
        F: Fn(&ToolChatRequest) -> Result<ToolChatResponse> + Send + Sync + 'static,
    {
        self.tool_chat_handler = Some(Arc::new(f));
        self
    }

    pub fn with_chat_handler<F>(mut self, f: F) -> Self
    where
        F: Fn(&ChatRequest) -> Result<String> + Send + Sync + 'static,
    {
        self.chat_handler = Some(Arc::new(f));
        self
    }

    pub fn push_json(&self, val: Value) {
        self.json_queue.lock().unwrap().push_back(val);
    }

    pub fn push_chat(&self, text: impl Into<String>) {
        self.chat_queue.lock().unwrap().push_back(text.into());
    }

    pub fn push_tool_chat(&self, resp: ToolChatResponse) {
        self.tool_chat_queue.lock().unwrap().push_back(resp);
    }
}

#[async_trait]
impl SemanticModel for MockModel {
    async fn generate_json(&self, _req: StructuredRequest) -> Result<Value> {
        self.json_queue
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| anyhow!("MockModel json_queue empty"))
    }
}

#[async_trait]
impl ChatModel for MockModel {
    async fn chat(&self, req: ChatRequest) -> Result<String> {
        if let Some(handler) = &self.chat_handler {
            return handler(&req);
        }
        self.chat_queue
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| anyhow!("MockModel chat_queue empty"))
    }

    async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
        if let Some(handler) = &self.tool_chat_handler {
            return handler(&req);
        }
        self.tool_chat_queue
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| anyhow!("MockModel tool_chat_queue empty"))
    }
}

#[async_trait]
impl<T: ChatModel + ?Sized> ChatModel for Arc<T> {
    async fn chat(&self, req: ChatRequest) -> Result<String> {
        (**self).chat(req).await
    }

    async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
        (**self).chat_with_tools(req).await
    }
}

#[async_trait]
impl<T: SemanticModel + ?Sized> SemanticModel for Arc<T> {
    async fn generate_json(&self, req: StructuredRequest) -> Result<Value> {
        (**self).generate_json(req).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run_async<F: std::future::Future<Output = ()>>(fut: F) {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(fut);
    }

    #[test]
    fn recording_and_replay_round_trip() {
        run_async(async {
            let dir = std::env::temp_dir().join(format!("mdp-llm-test-{}", std::process::id()));
            let cassette = dir.join("cassette.jsonl");
            let _ = std::fs::remove_file(&cassette);

            let mock = MockModel::new();
            mock.push_tool_chat(ToolChatResponse::text("hello from tool chat"));
            mock.push_chat("plain chat reply");

            let recorder = RecordingModel::new(mock, &cassette).unwrap();
            let req = ToolChatRequest {
                task: SemanticTask::ToolChat,
                messages: vec![ChatMessage::user("hi")],
                tools: vec![],
                temperature: Some(0.2),
                max_tokens: Some(128),
                cache_prefix_hint: true,
                keep_alive_secs: Some(60),
            };
            let r1 = recorder.chat_with_tools(req.clone()).await.unwrap();
            assert_eq!(r1.content.as_deref(), Some("hello from tool chat"));

            let chat_req = ChatRequest {
                task: SemanticTask::InteractiveChat,
                messages: vec![ChatMessage::user("ping")],
                temperature: None,
                max_tokens: None,
            };
            let c1 = recorder.chat(chat_req.clone()).await.unwrap();
            assert_eq!(c1, "plain chat reply");

            let replay = ReplayModel::from_file(&cassette).unwrap();
            let r2 = replay.chat_with_tools(req).await.unwrap();
            assert_eq!(r2.content, r1.content);
            let c2 = replay.chat(chat_req).await.unwrap();
            assert_eq!(c2, c1);

            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn generate_typed_repairs_once() {
        run_async(async {
            #[derive(Debug, Deserialize, PartialEq)]
            struct Out {
                answer: i32,
            }
            let mock = MockModel::new();
            mock.push_json(json!({ "wrong": "field" }));
            mock.push_json(json!({ "answer": 42 }));

            let res: Out = mock
                .generate_typed(StructuredRequest {
                    task: SemanticTask::custom("test"),
                    system_prompt: "sys".into(),
                    user_prompt: "give answer".into(),
                    schema: json!({"type": "object"}),
                    temperature: None,
                    max_tokens: None,
                })
                .await
                .unwrap();
            assert_eq!(res, Out { answer: 42 });
        });
    }
}
