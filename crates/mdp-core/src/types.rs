use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpisodeId(pub String);

impl EpisodeId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl fmt::Display for EpisodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AgentId(pub String);

impl AgentId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for AgentId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<String> for AgentId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitPolicy {
    Reply,
    All,
    Any,
    None,
}

impl Default for WaitPolicy {
    fn default() -> Self {
        Self::Reply
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HandoffTarget {
    Single(AgentId),
    Many(Vec<AgentId>),
}

impl HandoffTarget {
    pub fn targets(&self) -> Vec<AgentId> {
        match self {
            Self::Single(id) => vec![id.clone()],
            Self::Many(ids) => ids.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffInput {
    pub target: HandoffTarget,
    pub message: String,
    #[serde(default)]
    pub wait: WaitPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffStatus {
    Replied,
    Partial,
    Expired,
    Unavailable,
    Cancelled,
    TimedOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuityKind {
    Hot,
    PrefixCache,
    ColdRestart,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffReply {
    pub agent: AgentId,
    pub content: String,
    pub continuity: ContinuityKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffOutput {
    pub status: HandoffStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replies: Vec<HandoffReply>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expired: Vec<AgentId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable: Vec<AgentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpiryPolicy {
    /// Return `status: "expired"` to the caller so the reasoning model decides next steps.
    ReturnExpired,
    /// Automatically spawn a cold replacement continuation and tag reply `continuity: "cold_restart"`.
    AutoColdRestart,
}

impl Default for ExpiryPolicy {
    fn default() -> Self {
        Self::ReturnExpired
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrchestrationMode {
    LiveHandoff,
    Independent,
    SequentialDebate,
    ManagerWorker,
}

impl Default for OrchestrationMode {
    fn default() -> Self {
        Self::LiveHandoff
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalMcpServerSpec {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentSpec {
    pub id: AgentId,
    pub role: String,
    pub system_prompt: String,
    /// Optional model override (`provider::model`). Falls back to episode default model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Built-in local tool names allowed for this agent (in addition to `handoff` / `list_peers`).
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// External stdio MCP servers mounted exclusively for this agent.
    #[serde(default)]
    pub mcp_servers: Vec<ExternalMcpServerSpec>,
    /// Optional per-agent TTL override in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodePolicy {
    /// Maximum number of concurrently live (Running + Waiting) continuations.
    pub max_live_contexts: usize,
    /// Default per-continuation TTL in milliseconds while suspended.
    pub default_agent_ttl_ms: u64,
    /// Hard outer episode deadline in milliseconds.
    pub episode_deadline_ms: u64,
    /// Reserved time window at the end of the episode for final synthesis.
    pub synthesis_reserve_ms: u64,
    /// Maximum tool/reasoning rounds per agent turn.
    pub max_tool_rounds: usize,
    /// Maximum total handoff calls permitted across the episode.
    pub max_handoffs: usize,
    /// Suppress `handoff` during turn 0 of initial heads to guarantee divergent initial reasoning.
    pub initial_independent_turn: bool,
    /// Whether addressing an expired agent returns `expired` or triggers a cold restart.
    pub expiry_policy: ExpiryPolicy,
    /// Whether an agent not in `initial_heads` can be lazily spawned on first handoff.
    pub allow_lazy_spawn: bool,
    /// Enable provider prompt-cache / keep-alive hints.
    pub enable_cache_hints: bool,
}

impl Default for EpisodePolicy {
    fn default() -> Self {
        Self {
            max_live_contexts: 4,
            default_agent_ttl_ms: 30_000,
            episode_deadline_ms: 120_000,
            synthesis_reserve_ms: 15_000,
            max_tool_rounds: 8,
            max_handoffs: 24,
            initial_independent_turn: true,
            expiry_policy: ExpiryPolicy::ReturnExpired,
            allow_lazy_spawn: true,
            enable_cache_hints: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeConfig {
    pub initial_heads: Vec<AgentId>,
    pub synthesizer: AgentSpec,
    pub agents: Vec<AgentSpec>,
    #[serde(default)]
    pub policy: EpisodePolicy,
    #[serde(default)]
    pub mode: OrchestrationMode,
}

impl EpisodeConfig {
    pub fn default_team() -> Self {
        let primary = AgentSpec {
            id: AgentId::from("primary"),
            role: "Constructive architect".into(),
            system_prompt: "You are the primary architect. Construct a clear, coherent, well-structured solution. Use `handoff` to consult `critic`, `alternative`, or specialists when you need challenge or verification.".into(),
            model: None,
            allowed_tools: vec![],
            mcp_servers: vec![],
            ttl_ms: None,
            temperature: Some(0.3),
            max_tokens: Some(1024),
        };
        let critic = AgentSpec {
            id: AgentId::from("critic"),
            role: "Adversarial critic".into(),
            system_prompt: "You are an adversarial critic. Attack hidden assumptions, edge cases, and failure modes. Use `handoff` to challenge `primary` or request facts from `verifier`.".into(),
            model: None,
            allowed_tools: vec![],
            mcp_servers: vec![],
            ttl_ms: None,
            temperature: Some(0.4),
            max_tokens: Some(1024),
        };
        let alternative = AgentSpec {
            id: AgentId::from("alternative"),
            role: "Alternative framing head".into(),
            system_prompt: "You explore an alternative framing or unconventional approach to the problem. Challenge tunnel vision and surface overlooked trade-offs.".into(),
            model: None,
            allowed_tools: vec![],
            mcp_servers: vec![],
            ttl_ms: None,
            temperature: Some(0.6),
            max_tokens: Some(1024),
        };
        let verifier = AgentSpec {
            id: AgentId::from("verifier"),
            role: "Numeric & formal verifier".into(),
            system_prompt: "You verify numeric, logical, and formal claims using your `calc` tool. Return concise, verified findings.".into(),
            model: None,
            allowed_tools: vec!["calc".into()],
            mcp_servers: vec![],
            ttl_ms: None,
            temperature: Some(0.0),
            max_tokens: Some(512),
        };
        let synthesizer = AgentSpec {
            id: AgentId::from("synthesizer"),
            role: "Final synthesizer".into(),
            system_prompt: "Synthesize the independent reasoning branches and cross-examination findings into a single clear, accurate, decisive answer for the user.".into(),
            model: None,
            allowed_tools: vec![],
            mcp_servers: vec![],
            ttl_ms: None,
            temperature: Some(0.2),
            max_tokens: Some(1536),
        };

        Self {
            initial_heads: vec![
                AgentId::from("primary"),
                AgentId::from("critic"),
                AgentId::from("alternative"),
            ],
            synthesizer,
            agents: vec![primary, critic, alternative, verifier],
            policy: EpisodePolicy::default(),
            mode: OrchestrationMode::LiveHandoff,
        }
    }

    pub fn agent_spec(&self, id: &AgentId) -> Option<&AgentSpec> {
        self.agents.iter().find(|a| &a.id == id)
    }
}
