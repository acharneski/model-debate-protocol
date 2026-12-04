use crate::state::ContinuationState;
use crate::types::{AgentId, ContinuityKind, EpisodeId, HandoffStatus, OrchestrationMode, WaitPolicy};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EpisodeEventKind {
    EpisodeStarted {
        mode: OrchestrationMode,
        initial_heads: Vec<AgentId>,
    },
    AgentSpawned {
        agent: AgentId,
        continuity: ContinuityKind,
    },
    AgentStateChanged {
        agent: AgentId,
        from: ContinuationState,
        to: ContinuationState,
    },
    HandoffSent {
        call_id: String,
        from: AgentId,
        targets: Vec<AgentId>,
        wait: WaitPolicy,
    },
    HandoffWokePeer {
        call_id: String,
        from: AgentId,
        target: AgentId,
        continuity: ContinuityKind,
    },
    HandoffResolved {
        call_id: String,
        from: AgentId,
        status: HandoffStatus,
        replied_count: usize,
        expired_count: usize,
    },
    ToolCalled {
        agent: AgentId,
        tool: String,
    },
    AgentExpired {
        agent: AgentId,
        reason: String,
    },
    SynthesisStarted {
        branches_collected: usize,
    },
    EpisodeFinished {
        wall_time_ms: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeEvent {
    pub seq: u64,
    pub elapsed_ms: u64,
    #[serde(flatten)]
    pub event: EpisodeEventKind,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeMetrics {
    pub wall_time_ms: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub total_handoffs: usize,
    pub hot_resumes: usize,
    pub cold_restarts: usize,
    pub expirations: usize,
    pub peak_live_contexts: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerSummary {
    pub agent: AgentId,
    pub role: String,
    pub state: ContinuationState,
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeTrace {
    pub episode_id: EpisodeId,
    pub prompt: String,
    pub mode: OrchestrationMode,
    pub final_answer: String,
    pub branch_outputs: Vec<(AgentId, ContinuationState, String)>,
    pub metrics: EpisodeMetrics,
    pub events: Vec<EpisodeEvent>,
}
