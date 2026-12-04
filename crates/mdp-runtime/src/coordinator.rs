use crate::mcp::{BuiltinToolRegistry, McpClient, McpToolHandler};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use indexmap::IndexMap;
use mdp_core::{
    handoff_tool_schema, list_peers_tool_schema, AgentId, AgentSpec, ContinuityKind,
    ContinuationState, EpisodeConfig, EpisodeEvent, EpisodeEventKind, EpisodeId, EpisodeMetrics,
    EpisodeStateTracker, EpisodeTrace, ExpiryPolicy, HandoffInput, HandoffOutput, HandoffReply,
    HandoffStatus, OrchestrationMode, PeerSummary, WaitPolicy,
};
use mdp_llm::{
    ChatMessage, ChatModel, ChatRequest, SemanticTask, TokenUsage, ToolChatRequest, ToolDefinition,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio::time::Instant;

const MAX_REENTRANT_DEPTH: usize = 3;

pub trait ModelResolver: Send + Sync {
    fn resolve(&self, model_override: Option<&str>) -> Result<Arc<dyn ChatModel>>;
}

pub struct SingleModelResolver {
    model: Arc<dyn ChatModel>,
}

impl SingleModelResolver {
    pub fn new(model: Arc<dyn ChatModel>) -> Self {
        Self { model }
    }
}

impl ModelResolver for SingleModelResolver {
    fn resolve(&self, _model_override: Option<&str>) -> Result<Arc<dyn ChatModel>> {
        Ok(Arc::clone(&self.model))
    }
}

struct PeerEnvelope {
    #[allow(dead_code)]
    call_id: String,
    from: AgentId,
    message: String,
    reply_tx: Option<oneshot::Sender<SingleTargetOutcome>>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum SingleTargetOutcome {
    Replied(HandoffReply),
    Expired(AgentId),
    Unavailable(AgentId),
    Cancelled(AgentId),
}

struct ActorHandle {
    inbox_tx: mpsc::Sender<PeerEnvelope>,
}

struct CoordinatorInner {
    episode_id: EpisodeId,
    config: EpisodeConfig,
    started_at: Instant,
    deadline: Instant,
    tracker: Mutex<EpisodeStateTracker>,
    actors: Mutex<HashMap<AgentId, ActorHandle>>,
    settled_initial_heads: Mutex<HashSet<AgentId>>,
    settled_notify: Notify,
    branch_outputs: Mutex<IndexMap<AgentId, String>>,
    trace: Mutex<Vec<EpisodeEvent>>,
    metrics: Mutex<EpisodeMetrics>,
    builtins: Arc<BuiltinToolRegistry>,
    model_resolver: Arc<dyn ModelResolver>,
    cancel_tx: watch::Sender<bool>,
    handoff_counter: AtomicUsize,
    event_seq: AtomicU64,
}

impl CoordinatorInner {
    fn record_event(&self, event: EpisodeEventKind) {
        let seq = self.event_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        if let Ok(mut guard) = self.trace.lock() {
            guard.push(EpisodeEvent {
                seq,
                elapsed_ms,
                event,
            });
        }
    }

    fn record_usage(&self, usage: &TokenUsage) {
        if let Ok(mut m) = self.metrics.lock() {
            m.input_tokens = m.input_tokens.saturating_add(usage.input_tokens);
            m.output_tokens = m.output_tokens.saturating_add(usage.output_tokens);
            m.cached_input_tokens = m
                .cached_input_tokens
                .saturating_add(usage.cached_input_tokens);
        }
    }

    fn record_branch_output(&self, agent: &AgentId, output: String) {
        if let Ok(mut guard) = self.branch_outputs.lock() {
            guard.insert(agent.clone(), output);
        }
    }

    fn mark_initial_head_settled(&self, agent: &AgentId) {
        if !self.config.initial_heads.contains(agent) {
            return;
        }
        let all_done = {
            let mut guard = self.settled_initial_heads.lock().unwrap();
            guard.insert(agent.clone());
            self.config.initial_heads.iter().all(|h| guard.contains(h))
        };
        if all_done {
            self.settled_notify.notify_waiters();
        }
    }

    fn list_peers(&self) -> Vec<PeerSummary> {
        let tracker = self.tracker.lock().unwrap();
        self.config
            .agents
            .iter()
            .map(|spec| {
                let state = tracker
                    .state(&spec.id)
                    .unwrap_or(ContinuationState::Unstarted);
                let mut caps = spec.allowed_tools.clone();
                for srv in &spec.mcp_servers {
                    caps.push(format!("mcp:{}", srv.name));
                }
                PeerSummary {
                    agent: spec.id.clone(),
                    role: spec.role.clone(),
                    state,
                    capabilities: caps,
                }
            })
            .collect()
    }

    fn transition_suspend(&self, agent: &AgentId) {
        let mut tracker = self.tracker.lock().unwrap();
        if let Some(prev) = tracker.state(agent) {
            if prev == ContinuationState::Running && tracker.suspend(agent).is_ok() {
                drop(tracker);
                self.record_event(EpisodeEventKind::AgentStateChanged {
                    agent: agent.clone(),
                    from: prev,
                    to: ContinuationState::Waiting,
                });
            }
        }
    }

    fn transition_wake(&self, agent: &AgentId) {
        let mut tracker = self.tracker.lock().unwrap();
        if let Some(prev) = tracker.state(agent) {
            if prev == ContinuationState::Waiting && tracker.wake(agent).is_ok() {
                drop(tracker);
                self.record_event(EpisodeEventKind::AgentStateChanged {
                    agent: agent.clone(),
                    from: prev,
                    to: ContinuationState::Running,
                });
            }
        }
    }

    fn transition_expire(&self, agent: &AgentId, reason: &str) {
        let changed = {
            let mut tracker = self.tracker.lock().unwrap();
            let prev = tracker.state(agent);
            if prev.map(|s| s.is_live()).unwrap_or(false) && tracker.expire(agent).is_ok() {
                prev
            } else {
                None
            }
        };
        if let Some(prev) = changed {
            self.actors.lock().unwrap().remove(agent);
            if let Ok(mut m) = self.metrics.lock() {
                m.expirations += 1;
            }
            self.record_event(EpisodeEventKind::AgentStateChanged {
                agent: agent.clone(),
                from: prev,
                to: ContinuationState::Expired,
            });
            self.record_event(EpisodeEventKind::AgentExpired {
                agent: agent.clone(),
                reason: reason.to_string(),
            });
            self.mark_initial_head_settled(agent);
        }
    }

    fn transition_finish(&self, agent: &AgentId) {
        let changed = {
            let mut tracker = self.tracker.lock().unwrap();
            let prev = tracker.state(agent);
            if prev.map(|s| s.is_live()).unwrap_or(false) && tracker.finish(agent).is_ok() {
                prev
            } else {
                None
            }
        };
        if let Some(prev) = changed {
            self.actors.lock().unwrap().remove(agent);
            self.record_event(EpisodeEventKind::AgentStateChanged {
                agent: agent.clone(),
                from: prev,
                to: ContinuationState::Done,
            });
            self.mark_initial_head_settled(agent);
        }
    }
}

/// Per-agent in-process MCP handler enforcing strict capability isolation.
struct AgentMcpHandler {
    inner: Arc<CoordinatorInner>,
    agent_id: AgentId,
    allowed_tools: Vec<String>,
    handoff_enabled: bool,
}

#[async_trait]
impl McpToolHandler for AgentMcpHandler {
    async fn list_tools(&self) -> Vec<ToolDefinition> {
        let mut tools = Vec::new();
        if self.handoff_enabled {
            tools.push(ToolDefinition {
                name: "handoff".into(),
                description: "Send a message to one or more peer agents, resuming any suspended live continuation in place.".into(),
                input_schema: handoff_tool_schema(),
            });
            tools.push(ToolDefinition {
                name: "list_peers".into(),
                description: "List peer agents, their current lifecycle state, and MCP capabilities.".into(),
                input_schema: list_peers_tool_schema(),
            });
        }
        for name in &self.allowed_tools {
            if let Some(def) = BuiltinToolRegistry::definition(name) {
                tools.push(def);
            }
        }
        tools
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value> {
        self.inner.record_event(EpisodeEventKind::ToolCalled {
            agent: self.agent_id.clone(),
            tool: name.to_string(),
        });
        if name == "list_peers" {
            if !self.handoff_enabled {
                return Err(anyhow!("list_peers is disabled for this episode mode"));
            }
            return Ok(serde_json::to_value(self.inner.list_peers())?);
        }
        if !self.allowed_tools.iter().any(|t| t == name) {
            return Err(anyhow!(
                "tool '{}' is not in agent '{}' capability set",
                name,
                self.agent_id
            ));
        }
        self.inner.builtins.call(name, arguments).await
    }
}

pub struct EpisodeCoordinator {
    config: EpisodeConfig,
    model_resolver: Arc<dyn ModelResolver>,
}

impl EpisodeCoordinator {
    pub fn new(config: EpisodeConfig, model_resolver: Arc<dyn ModelResolver>) -> Self {
        Self {
            config,
            model_resolver,
        }
    }

    pub fn with_single_model(config: EpisodeConfig, model: Arc<dyn ChatModel>) -> Self {
        Self::new(config, Arc::new(SingleModelResolver::new(model)))
    }

    pub async fn run_episode(
        &self,
        episode_id: EpisodeId,
        prompt: impl Into<String>,
    ) -> Result<EpisodeTrace> {
        let prompt = prompt.into();
        match self.config.mode {
            OrchestrationMode::LiveHandoff => {
                self.run_live_handoff(episode_id, prompt, true).await
            }
            OrchestrationMode::Independent => {
                self.run_live_handoff(episode_id, prompt, false).await
            }
            OrchestrationMode::SequentialDebate => {
                self.run_sequential_debate(episode_id, prompt).await
            }
            OrchestrationMode::ManagerWorker => {
                self.run_manager_worker(episode_id, prompt).await
            }
        }
    }

    async fn run_live_handoff(
        &self,
        episode_id: EpisodeId,
        prompt: String,
        handoff_enabled: bool,
    ) -> Result<EpisodeTrace> {
        let started_at = Instant::now();
        let deadline = started_at + Duration::from_millis(self.config.policy.episode_deadline_ms);
        let reserve = Duration::from_millis(
            self.config
                .policy
                .synthesis_reserve_ms
                .min(self.config.policy.episode_deadline_ms / 2),
        );
        let synthesis_cutoff = deadline
            .checked_sub(reserve)
            .unwrap_or(started_at + Duration::from_millis(10));

        let agent_ids: Vec<AgentId> = self.config.agents.iter().map(|a| a.id.clone()).collect();
        let tracker = EpisodeStateTracker::new(agent_ids, self.config.policy.max_live_contexts);
        let (cancel_tx, _) = watch::channel(false);

        let inner = Arc::new(CoordinatorInner {
            episode_id: episode_id.clone(),
            config: self.config.clone(),
            started_at,
            deadline,
            tracker: Mutex::new(tracker),
            actors: Mutex::new(HashMap::new()),
            settled_initial_heads: Mutex::new(HashSet::new()),
            settled_notify: Notify::new(),
            branch_outputs: Mutex::new(IndexMap::new()),
            trace: Mutex::new(Vec::new()),
            metrics: Mutex::new(EpisodeMetrics::default()),
            builtins: Arc::new(BuiltinToolRegistry::new()),
            model_resolver: Arc::clone(&self.model_resolver),
            cancel_tx,
            handoff_counter: AtomicUsize::new(0),
            event_seq: AtomicU64::new(0),
        });

        inner.record_event(EpisodeEventKind::EpisodeStarted {
            mode: self.config.mode,
            initial_heads: self.config.initial_heads.clone(),
        });

        // Phase 1: Deterministic fan-out across initial_heads.
        for head_id in &self.config.initial_heads {
            let Some(spec) = self.config.agent_spec(head_id).cloned() else {
                continue;
            };
            let spawned = {
                let mut t = inner.tracker.lock().unwrap();
                t.spawn(&spec.id, false).is_ok()
            };
            if !spawned {
                continue;
            }
            spawn_actor(
                Arc::clone(&inner),
                spec,
                Some(prompt.clone()),
                None,
                handoff_enabled,
                true,
                ContinuityKind::Hot,
            );
        }

        // Wait until all initial heads settle OR synthesis_cutoff is reached.
        let all_settled = async {
            loop {
                let done = {
                    let g = inner.settled_initial_heads.lock().unwrap();
                    inner.config.initial_heads.iter().all(|h| g.contains(h))
                };
                if done {
                    break;
                }
                inner.settled_notify.notified().await;
            }
        };
        let _ = tokio::time::timeout_at(synthesis_cutoff, all_settled).await;

        // Phase 3: Hard temporal collapse into synthesis.
        let _ = inner.cancel_tx.send(true);
        // Yield briefly so cancelled actors record terminal states.
        tokio::task::yield_now().await;

        // Mark any still-live actors as Done/Expired at cutoff.
        let live_agents: Vec<AgentId> = {
            let t = inner.tracker.lock().unwrap();
            t.all_states()
                .iter()
                .filter(|(_, s)| s.is_live())
                .map(|(id, _)| id.clone())
                .collect()
        };
        for id in live_agents {
            let settled = inner.settled_initial_heads.lock().unwrap().contains(&id);
            if settled {
                inner.transition_finish(&id);
            } else {
                inner.transition_expire(&id, "episode_synthesis_cutoff");
            }
        }

        finalize_with_synthesis(&inner, &prompt).await
    }

    async fn run_sequential_debate(
        &self,
        episode_id: EpisodeId,
        prompt: String,
    ) -> Result<EpisodeTrace> {
        let started_at = Instant::now();
        let deadline = started_at + Duration::from_millis(self.config.policy.episode_deadline_ms);
        let agent_ids: Vec<AgentId> = self.config.agents.iter().map(|a| a.id.clone()).collect();
        let tracker = EpisodeStateTracker::new(agent_ids, 1);
        let (cancel_tx, _) = watch::channel(false);

        let inner = Arc::new(CoordinatorInner {
            episode_id,
            config: self.config.clone(),
            started_at,
            deadline,
            tracker: Mutex::new(tracker),
            actors: Mutex::new(HashMap::new()),
            settled_initial_heads: Mutex::new(HashSet::new()),
            settled_notify: Notify::new(),
            branch_outputs: Mutex::new(IndexMap::new()),
            trace: Mutex::new(Vec::new()),
            metrics: Mutex::new(EpisodeMetrics::default()),
            builtins: Arc::new(BuiltinToolRegistry::new()),
            model_resolver: Arc::clone(&self.model_resolver),
            cancel_tx,
            handoff_counter: AtomicUsize::new(0),
            event_seq: AtomicU64::new(0),
        });

        inner.record_event(EpisodeEventKind::EpisodeStarted {
            mode: OrchestrationMode::SequentialDebate,
            initial_heads: self.config.initial_heads.clone(),
        });

        let mut transcript = String::new();
        for head_id in &self.config.initial_heads {
            if Instant::now() >= deadline {
                break;
            }
            let Some(spec) = self.config.agent_spec(head_id).cloned() else {
                continue;
            };
            let _ = inner.tracker.lock().unwrap().spawn(&spec.id, true);
            inner.record_event(EpisodeEventKind::AgentSpawned {
                agent: spec.id.clone(),
                continuity: ContinuityKind::ColdRestart,
            });
            let model = inner.model_resolver.resolve(spec.model.as_deref())?;
            let user_msg = if transcript.is_empty() {
                prompt.clone()
            } else {
                format!("{prompt}\n\nPrior speakers:\n{transcript}")
            };
            let resp = model
                .chat_with_tools(ToolChatRequest {
                    task: SemanticTask::ToolChat,
                    messages: vec![
                        ChatMessage::system(spec.system_prompt.clone()),
                        ChatMessage::user(user_msg),
                    ],
                    tools: Vec::new(),
                    temperature: spec.temperature,
                    max_tokens: spec.max_tokens,
                    cache_prefix_hint: false,
                    keep_alive_secs: None,
                })
                .await?;
            inner.record_usage(&resp.usage);
            let text = resp.content.unwrap_or_default();
            inner.record_branch_output(&spec.id, text.clone());
            transcript.push_str(&format!("\n[{}]: {}\n", spec.id, text));
            inner.transition_finish(&spec.id);
        }

        finalize_with_synthesis(&inner, &prompt).await
    }

    async fn run_manager_worker(
        &self,
        episode_id: EpisodeId,
        prompt: String,
    ) -> Result<EpisodeTrace> {
        // Manager-worker baseline: only the first initial head starts, and every handoff
        // spawns a fresh cold worker (no hot context retention).
        let mut cfg = self.config.clone();
        cfg.initial_heads = cfg.initial_heads.into_iter().take(1).collect();
        cfg.policy.initial_independent_turn = false;
        cfg.policy.default_agent_ttl_ms = 1; // Immediately expire suspended workers
        cfg.policy.expiry_policy = ExpiryPolicy::AutoColdRestart;
        cfg.mode = OrchestrationMode::ManagerWorker;
        let coord = EpisodeCoordinator::new(cfg, Arc::clone(&self.model_resolver));
        coord.run_live_handoff(episode_id, prompt, true).await
    }
}

async fn finalize_with_synthesis(inner: &Arc<CoordinatorInner>, prompt: &str) -> Result<EpisodeTrace> {
    let branch_outputs: Vec<(AgentId, ContinuationState, String)> = {
        let outputs = inner.branch_outputs.lock().unwrap();
        let tracker = inner.tracker.lock().unwrap();
        outputs
            .iter()
            .map(|(id, text)| {
                let st = tracker.state(id).unwrap_or(ContinuationState::Done);
                (id.clone(), st, text.clone())
            })
            .collect()
    };

    inner.record_event(EpisodeEventKind::SynthesisStarted {
        branches_collected: branch_outputs.len(),
    });

    let mut summary_body = format!("Original user request:\n{prompt}\n\nBranch outputs:\n");
    for (id, st, text) in &branch_outputs {
        summary_body.push_str(&format!("\n--- {} ({:?}) ---\n{}\n", id, st, text));
    }

    let synth_spec = &inner.config.synthesizer;
    let synth_model = inner.model_resolver.resolve(synth_spec.model.as_deref())?;
    let synth_fut = synth_model.chat(ChatRequest {
        task: SemanticTask::custom("episode_synthesis"),
        messages: vec![
            ChatMessage::system(synth_spec.system_prompt.clone()),
            ChatMessage::user(summary_body),
        ],
        temperature: synth_spec.temperature,
        max_tokens: synth_spec.max_tokens,
    });

    let final_answer = match tokio::time::timeout_at(inner.deadline, synth_fut).await {
        Ok(Ok(ans)) => ans,
        Ok(Err(e)) => format!("Synthesis error: {e}"),
        Err(_) => branch_outputs
            .first()
            .map(|(_, _, t)| t.clone())
            .unwrap_or_else(|| "Episode timed out before synthesis completed.".into()),
    };

    let wall_time_ms = inner.started_at.elapsed().as_millis() as u64;
    inner.record_event(EpisodeEventKind::EpisodeFinished { wall_time_ms });

    let mut metrics = inner.metrics.lock().unwrap().clone();
    metrics.wall_time_ms = wall_time_ms;
    metrics.peak_live_contexts = inner.tracker.lock().unwrap().peak_live_contexts();

    let events = inner.trace.lock().unwrap().clone();
    Ok(EpisodeTrace {
        episode_id: inner.episode_id.clone(),
        prompt: prompt.to_string(),
        mode: inner.config.mode,
        final_answer,
        branch_outputs,
        metrics,
        events,
    })
}

fn spawn_actor(
    inner: Arc<CoordinatorInner>,
    spec: AgentSpec,
    initial_prompt: Option<String>,
    initial_envelope: Option<PeerEnvelope>,
    handoff_enabled: bool,
    is_initial_head: bool,
    spawn_continuity: ContinuityKind,
) -> mpsc::Sender<PeerEnvelope> {
    let (inbox_tx, inbox_rx) = mpsc::channel::<PeerEnvelope>(16);
    inner
        .actors
        .lock()
        .unwrap()
        .insert(spec.id.clone(), ActorHandle {
            inbox_tx: inbox_tx.clone(),
        });
    inner.record_event(EpisodeEventKind::AgentSpawned {
        agent: spec.id.clone(),
        continuity: spawn_continuity,
    });

    let inner_clone = Arc::clone(&inner);
    tokio::spawn(async move {
        run_continuation_actor(
            inner_clone,
            spec,
            initial_prompt,
            initial_envelope,
            inbox_rx,
            handoff_enabled,
            is_initial_head,
            spawn_continuity,
        )
        .await;
    });
    inbox_tx
}

#[allow(clippy::too_many_arguments)]
async fn run_continuation_actor(
    inner: Arc<CoordinatorInner>,
    spec: AgentSpec,
    initial_prompt: Option<String>,
    initial_envelope: Option<PeerEnvelope>,
    mut inbox_rx: mpsc::Receiver<PeerEnvelope>,
    handoff_enabled: bool,
    is_initial_head: bool,
    spawn_continuity: ContinuityKind,
) {
    let mut cancel_rx = inner.cancel_tx.subscribe();
    let Ok(model) = inner.model_resolver.resolve(spec.model.as_deref()) else {
        inner.transition_expire(&spec.id, "model_resolution_failed");
        return;
    };

    // Connect per-agent isolated in-process MCP server over `tokio::io::duplex`.
    let handler = Arc::new(AgentMcpHandler {
        inner: Arc::clone(&inner),
        agent_id: spec.id.clone(),
        allowed_tools: spec.allowed_tools.clone(),
        handoff_enabled,
    });
    let Ok(in_proc_mcp) = McpClient::connect_in_process(handler).await else {
        inner.transition_expire(&spec.id, "mcp_connect_failed");
        return;
    };

    // Connect any external stdio MCP servers configured exclusively for this agent.
    let mut external_clients: Vec<(McpClient, Vec<ToolDefinition>)> = Vec::new();
    for srv in &spec.mcp_servers {
        if let Ok(cli) = McpClient::connect_stdio(srv).await {
            if let Ok(defs) = cli.list_tools().await {
                external_clients.push((cli, defs));
            }
        }
    }

    let base_tools = in_proc_mcp.list_tools().await.unwrap_or_default();
    let mut all_tools = base_tools;
    for (_, defs) in &external_clients {
        all_tools.extend(defs.clone());
    }

    let mut messages = vec![ChatMessage::system(spec.system_prompt.clone())];
    let mut turn_index = 0usize;

    // Step 1: Process initial prompt or triggering peer envelope.
    if let Some(prompt) = initial_prompt {
        messages.push(ChatMessage::user(prompt));
        let suppress_handoff =
            is_initial_head && inner.config.policy.initial_independent_turn && turn_index == 0;
        let out = run_agent_turn(
            &inner,
            &spec,
            &model,
            &in_proc_mcp,
            &external_clients,
            &all_tools,
            &mut messages,
            &mut inbox_rx,
            &mut cancel_rx,
            suppress_handoff,
            0,
        )
        .await;
        turn_index += 1;
        if let Some(text) = out {
            inner.record_branch_output(&spec.id, text);
        }
        inner.mark_initial_head_settled(&spec.id);
    } else if let Some(env) = initial_envelope {
        messages.push(ChatMessage::user(format!(
            "[Handoff from {}]: {}",
            env.from, env.message
        )));
        let out = run_agent_turn(
            &inner,
            &spec,
            &model,
            &in_proc_mcp,
            &external_clients,
            &all_tools,
            &mut messages,
            &mut inbox_rx,
            &mut cancel_rx,
            false,
            0,
        )
        .await;
        turn_index += 1;
        let content = out.unwrap_or_default();
        inner.record_branch_output(&spec.id, content.clone());
        if let Some(tx) = env.reply_tx {
            let _ = tx.send(SingleTargetOutcome::Replied(HandoffReply {
                agent: spec.id.clone(),
                content,
                continuity: spawn_continuity,
            }));
        }
    }

    let _ = turn_index;
    let ttl = Duration::from_millis(spec.ttl_ms.unwrap_or(inner.config.policy.default_agent_ttl_ms));

    // Step 2: Stay hot & suspended (`Waiting`) up to TTL so peers can wake and resume this context.
    loop {
        if *cancel_rx.borrow() {
            inner.transition_finish(&spec.id);
            return;
        }
        inner.transition_suspend(&spec.id);
        let ttl_sleep = tokio::time::sleep(ttl);
        tokio::pin!(ttl_sleep);

        enum WaitEvent {
            Cancelled,
            Expired,
            Peer(Option<PeerEnvelope>),
        }

        let ev = {
            let cancel_fut = cancel_rx.changed();
            tokio::pin!(cancel_fut);
            let recv_fut = inbox_rx.recv();
            tokio::pin!(recv_fut);
            std::future::poll_fn(|cx| {
                if cancel_fut.as_mut().poll(cx).is_ready() {
                    return std::task::Poll::Ready(WaitEvent::Cancelled);
                }
                if let std::task::Poll::Ready(msg) = recv_fut.as_mut().poll(cx) {
                    return std::task::Poll::Ready(WaitEvent::Peer(msg));
                }
                if ttl_sleep.as_mut().poll(cx).is_ready() {
                    return std::task::Poll::Ready(WaitEvent::Expired);
                }
                std::task::Poll::Pending
            })
            .await
        };

        match ev {
            WaitEvent::Cancelled => {
                inner.transition_finish(&spec.id);
                return;
            }
            WaitEvent::Expired => {
                inner.transition_expire(&spec.id, "ttl_expired");
                return;
            }
            WaitEvent::Peer(maybe_env) => {
                let Some(env) = maybe_env else {
                    inner.transition_finish(&spec.id);
                    return;
                };
                inner.transition_wake(&spec.id);
                messages.push(ChatMessage::user(format!(
                    "[Handoff from {}]: {}",
                    env.from, env.message
                )));
                let out = run_agent_turn(
                    &inner,
                    &spec,
                    &model,
                    &in_proc_mcp,
                    &external_clients,
                    &all_tools,
                    &mut messages,
                    &mut inbox_rx,
                    &mut cancel_rx,
                    false,
                    0,
                )
                .await;
                let content = out.unwrap_or_default();
                inner.record_branch_output(&spec.id, content.clone());
                if let Some(tx) = env.reply_tx {
                    let _ = tx.send(SingleTargetOutcome::Replied(HandoffReply {
                        agent: spec.id.clone(),
                        content,
                        continuity: ContinuityKind::Hot,
                    }));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_agent_turn(
    inner: &Arc<CoordinatorInner>,
    spec: &AgentSpec,
    model: &Arc<dyn ChatModel>,
    in_proc_mcp: &McpClient,
    external_clients: &[(McpClient, Vec<ToolDefinition>)],
    all_tools: &[ToolDefinition],
    messages: &mut Vec<ChatMessage>,
    inbox_rx: &mut mpsc::Receiver<PeerEnvelope>,
    cancel_rx: &mut watch::Receiver<bool>,
    suppress_handoff_first_round: bool,
    reentrant_depth: usize,
) -> Option<String> {
    let max_rounds = inner.config.policy.max_tool_rounds.max(1);
    let ttl_secs = spec
        .ttl_ms
        .unwrap_or(inner.config.policy.default_agent_ttl_ms)
        / 1000;

    for round in 0..max_rounds {
        if *cancel_rx.borrow() {
            return None;
        }
        let tools_for_round: Vec<ToolDefinition> = if suppress_handoff_first_round && round == 0 {
            all_tools
                .iter()
                .filter(|t| t.name != "handoff")
                .cloned()
                .collect()
        } else {
            all_tools.to_vec()
        };

        let req = ToolChatRequest {
            task: SemanticTask::ToolChat,
            messages: messages.clone(),
            tools: tools_for_round,
            temperature: spec.temperature,
            max_tokens: spec.max_tokens,
            cache_prefix_hint: inner.config.policy.enable_cache_hints,
            keep_alive_secs: if inner.config.policy.enable_cache_hints {
                Some(ttl_secs.max(1))
            } else {
                None
            },
        };

        let resp = {
            let cancel_fut = cancel_rx.changed();
            tokio::pin!(cancel_fut);
            let call_fut = model.chat_with_tools(req);
            tokio::pin!(call_fut);
            let raced = std::future::poll_fn(|cx| {
                if cancel_fut.as_mut().poll(cx).is_ready() {
                    return std::task::Poll::Ready(None);
                }
                if let std::task::Poll::Ready(r) = call_fut.as_mut().poll(cx) {
                    return std::task::Poll::Ready(Some(r));
                }
                std::task::Poll::Pending
            })
            .await;
            match raced {
                Some(Ok(v)) => v,
                _ => return None,
            }
        };
        inner.record_usage(&resp.usage);

        if resp.tool_calls.is_empty() {
            let text = resp.content.unwrap_or_default();
            messages.push(ChatMessage::assistant(text.clone()));
            return Some(text);
        }

        messages.push(ChatMessage::assistant_tool_calls(
            resp.content.clone(),
            resp.tool_calls.clone(),
        ));

        for tc in resp.tool_calls {
            let tool_result_str = if tc.name == "handoff" {
                let out = execute_handoff_in_actor(
                    inner,
                    spec,
                    model,
                    in_proc_mcp,
                    external_clients,
                    all_tools,
                    messages,
                    inbox_rx,
                    cancel_rx,
                    tc.arguments,
                    reentrant_depth,
                )
                .await;
                serde_json::to_string(&out).unwrap_or_else(|_| "{}".into())
            } else if let Some((ext_cli, _)) = external_clients
                .iter()
                .find(|(_, defs)| defs.iter().any(|d| d.name == tc.name))
            {
                inner.record_event(EpisodeEventKind::ToolCalled {
                    agent: spec.id.clone(),
                    tool: tc.name.clone(),
                });
                match ext_cli.call_tool(&tc.name, tc.arguments).await {
                    Ok(v) => serde_json::to_string(&v).unwrap_or_default(),
                    Err(e) => json!({ "error": e.to_string() }).to_string(),
                }
            } else {
                match in_proc_mcp.call_tool(&tc.name, tc.arguments).await {
                    Ok(v) => serde_json::to_string(&v).unwrap_or_default(),
                    Err(e) => json!({ "error": e.to_string() }).to_string(),
                }
            };

            messages.push(ChatMessage::tool_result(tc.id, tc.name, tool_result_str));
        }
    }

    messages
        .iter()
        .rev()
        .find(|m| !m.content.is_empty())
        .map(|m| m.content.clone())
}

// Helper to allow async recursion cleanly without adding an external crate.
fn run_agent_turn_boxed<'a>(
    inner: &'a Arc<CoordinatorInner>,
    spec: &'a AgentSpec,
    model: &'a Arc<dyn ChatModel>,
    in_proc_mcp: &'a McpClient,
    external_clients: &'a [(McpClient, Vec<ToolDefinition>)],
    all_tools: &'a [ToolDefinition],
    messages: &'a mut Vec<ChatMessage>,
    inbox_rx: &'a mut mpsc::Receiver<PeerEnvelope>,
    cancel_rx: &'a mut watch::Receiver<bool>,
    suppress_handoff_first_round: bool,
    reentrant_depth: usize,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>> {
    Box::pin(run_agent_turn(
        inner,
        spec,
        model,
        in_proc_mcp,
        external_clients,
        all_tools,
        messages,
        inbox_rx,
        cancel_rx,
        suppress_handoff_first_round,
        reentrant_depth,
    ))
}

#[allow(clippy::too_many_arguments)]
async fn execute_handoff_in_actor(
    inner: &Arc<CoordinatorInner>,
    spec: &AgentSpec,
    model: &Arc<dyn ChatModel>,
    in_proc_mcp: &McpClient,
    external_clients: &[(McpClient, Vec<ToolDefinition>)],
    all_tools: &[ToolDefinition],
    messages: &mut Vec<ChatMessage>,
    inbox_rx: &mut mpsc::Receiver<PeerEnvelope>,
    cancel_rx: &mut watch::Receiver<bool>,
    raw_args: Value,
    reentrant_depth: usize,
) -> HandoffOutput {
    let input: HandoffInput = match serde_json::from_value(raw_args) {
        Ok(i) => i,
        Err(e) => {
            return HandoffOutput {
                status: HandoffStatus::Unavailable,
                replies: vec![],
                expired: vec![],
                unavailable: vec![],
                note: Some(format!("invalid handoff arguments: {e}")),
            };
        }
    };

    let targets = input.target.targets();
    if targets.is_empty() {
        return HandoffOutput {
            status: HandoffStatus::Unavailable,
            replies: vec![],
            expired: vec![],
            unavailable: vec![],
            note: Some("handoff requires at least one target".into()),
        };
    }

    let count = inner.handoff_counter.fetch_add(1, Ordering::Relaxed) + 1;
    if count > inner.config.policy.max_handoffs {
        return HandoffOutput {
            status: HandoffStatus::Unavailable,
            replies: vec![],
            expired: vec![],
            unavailable: targets,
            note: Some("episode max_handoffs budget exceeded".into()),
        };
    }
    if reentrant_depth >= MAX_REENTRANT_DEPTH {
        return HandoffOutput {
            status: HandoffStatus::Unavailable,
            replies: vec![],
            expired: vec![],
            unavailable: targets,
            note: Some("max reentrant handoff depth exceeded".into()),
        };
    }

    if let Ok(mut m) = inner.metrics.lock() {
        m.total_handoffs += 1;
    }

    let call_id = format!("ho-{count}");
    inner.record_event(EpisodeEventKind::HandoffSent {
        call_id: call_id.clone(),
        from: spec.id.clone(),
        targets: targets.clone(),
        wait: input.wait,
    });

    let mut pending_rxs: Vec<(AgentId, oneshot::Receiver<SingleTargetOutcome>)> = Vec::new();
    let mut expired = Vec::new();
    let mut unavailable = Vec::new();

    for target in &targets {
        if target == &spec.id {
            unavailable.push(target.clone());
            continue;
        }
        let Some(target_spec) = inner.config.agent_spec(target).cloned() else {
            unavailable.push(target.clone());
            continue;
        };

        let (reply_tx, reply_rx) = if input.wait == WaitPolicy::None {
            (None, None)
        } else {
            let (tx, rx) = oneshot::channel();
            (Some(tx), Some(rx))
        };

        let envelope = PeerEnvelope {
            call_id: call_id.clone(),
            from: spec.id.clone(),
            message: input.message.clone(),
            reply_tx,
        };

        // Atomically inspect target state and either wake/enqueue or spawn.
        enum DispatchAction {
            DeliverLive(mpsc::Sender<PeerEnvelope>),
            SpawnFresh(ContinuityKind),
            Expired,
            Unavailable,
        }

        let action = {
            let mut tracker = inner.tracker.lock().unwrap();
            let st = tracker
                .state(target)
                .unwrap_or(ContinuationState::Unstarted);
            match st {
                ContinuationState::Running | ContinuationState::Waiting => {
                    if let Some(handle) = inner.actors.lock().unwrap().get(target) {
                        DispatchAction::DeliverLive(handle.inbox_tx.clone())
                    } else {
                        DispatchAction::Unavailable
                    }
                }
                ContinuationState::Unstarted => {
                    if !inner.config.policy.allow_lazy_spawn {
                        DispatchAction::Unavailable
                    } else if tracker.spawn(target, false).is_ok() {
                        DispatchAction::SpawnFresh(ContinuityKind::ColdRestart)
                    } else {
                        DispatchAction::Unavailable
                    }
                }
                ContinuationState::Expired => match inner.config.policy.expiry_policy {
                    ExpiryPolicy::ReturnExpired => DispatchAction::Expired,
                    ExpiryPolicy::AutoColdRestart => {
                        if tracker.spawn(target, true).is_ok() {
                            DispatchAction::SpawnFresh(ContinuityKind::ColdRestart)
                        } else {
                            DispatchAction::Unavailable
                        }
                    }
                },
                ContinuationState::Done => match inner.config.policy.expiry_policy {
                    ExpiryPolicy::ReturnExpired => DispatchAction::Unavailable,
                    ExpiryPolicy::AutoColdRestart => {
                        if tracker.spawn(target, true).is_ok() {
                            DispatchAction::SpawnFresh(ContinuityKind::ColdRestart)
                        } else {
                            DispatchAction::Unavailable
                        }
                    }
                },
            }
        };

        match action {
            DispatchAction::DeliverLive(tx) => {
                if tx.send(envelope).await.is_ok() {
                    if let Ok(mut m) = inner.metrics.lock() {
                        m.hot_resumes += 1;
                    }
                    inner.record_event(EpisodeEventKind::HandoffWokePeer {
                        call_id: call_id.clone(),
                        from: spec.id.clone(),
                        target: target.clone(),
                        continuity: ContinuityKind::Hot,
                    });
                    if let Some(rx) = reply_rx {
                        pending_rxs.push((target.clone(), rx));
                    }
                } else {
                    expired.push(target.clone());
                }
            }
            DispatchAction::SpawnFresh(cont) => {
                if let Ok(mut m) = inner.metrics.lock() {
                    m.cold_restarts += 1;
                }
                inner.record_event(EpisodeEventKind::HandoffWokePeer {
                    call_id: call_id.clone(),
                    from: spec.id.clone(),
                    target: target.clone(),
                    continuity: cont,
                });
                spawn_actor(
                    Arc::clone(inner),
                    target_spec,
                    None,
                    Some(envelope),
                    true,
                    false,
                    cont,
                );
                if let Some(rx) = reply_rx {
                    pending_rxs.push((target.clone(), rx));
                }
            }
            DispatchAction::Expired => expired.push(target.clone()),
            DispatchAction::Unavailable => unavailable.push(target.clone()),
        }
    }

    // Fire-and-forget (`wait = "none"`): do not yield.
    if input.wait == WaitPolicy::None {
        let status = if expired.is_empty() && unavailable.is_empty() {
            HandoffStatus::Replied
        } else if expired.len() == targets.len() {
            HandoffStatus::Expired
        } else if unavailable.len() == targets.len() {
            HandoffStatus::Unavailable
        } else {
            HandoffStatus::Partial
        };
        inner.record_event(EpisodeEventKind::HandoffResolved {
            call_id,
            from: spec.id.clone(),
            status,
            replied_count: 0,
            expired_count: expired.len(),
        });
        return HandoffOutput {
            status,
            replies: vec![],
            expired,
            unavailable,
            note: Some("dispatched with wait=none".into()),
        };
    }

    // Yield and wait for replies while still handling reentrant peer wakeups (e.g. A -> B -> C -> A).
    let mut replies: Vec<HandoffReply> = Vec::new();
    let (agg_tx, mut agg_rx) = mpsc::channel::<SingleTargetOutcome>(pending_rxs.len().max(1));
    let mut remaining = pending_rxs.len();

    for (target_id, rx) in pending_rxs {
        let tx = agg_tx.clone();
        tokio::spawn(async move {
            let outcome = match rx.await {
                Ok(o) => o,
                Err(_) => SingleTargetOutcome::Expired(target_id),
            };
            let _ = tx.send(outcome).await;
        });
    }
    drop(agg_tx);

    let wait_ttl = Duration::from_millis(spec.ttl_ms.unwrap_or(inner.config.policy.default_agent_ttl_ms));
    let wait_deadline = tokio::time::sleep(wait_ttl);
    tokio::pin!(wait_deadline);
    let mut timed_out = false;
    let mut cancelled = false;

    while remaining > 0 {
        inner.transition_suspend(&spec.id);

        enum HandoffWaitEvent {
            Cancelled,
            TimedOut,
            Outcome(Option<SingleTargetOutcome>),
            Peer(Option<PeerEnvelope>),
        }

        let ev = {
            let cancel_fut = cancel_rx.changed();
            tokio::pin!(cancel_fut);
            let out_fut = agg_rx.recv();
            tokio::pin!(out_fut);
            let peer_fut = inbox_rx.recv();
            tokio::pin!(peer_fut);
            std::future::poll_fn(|cx| {
                if cancel_fut.as_mut().poll(cx).is_ready() {
                    return std::task::Poll::Ready(HandoffWaitEvent::Cancelled);
                }
                if let std::task::Poll::Ready(o) = out_fut.as_mut().poll(cx) {
                    return std::task::Poll::Ready(HandoffWaitEvent::Outcome(o));
                }
                if let std::task::Poll::Ready(p) = peer_fut.as_mut().poll(cx) {
                    return std::task::Poll::Ready(HandoffWaitEvent::Peer(p));
                }
                if wait_deadline.as_mut().poll(cx).is_ready() {
                    return std::task::Poll::Ready(HandoffWaitEvent::TimedOut);
                }
                std::task::Poll::Pending
            })
            .await
        };

        match ev {
            HandoffWaitEvent::Cancelled => {
                cancelled = true;
                break;
            }
            HandoffWaitEvent::TimedOut => {
                timed_out = true;
                break;
            }
            HandoffWaitEvent::Outcome(maybe_out) => {
                inner.transition_wake(&spec.id);
                let Some(outcome) = maybe_out else {
                    break;
                };
                remaining = remaining.saturating_sub(1);
                match outcome {
                    SingleTargetOutcome::Replied(r) => {
                        replies.push(r);
                        if input.wait == WaitPolicy::Any {
                            break;
                        }
                    }
                    SingleTargetOutcome::Expired(id) => expired.push(id),
                    SingleTargetOutcome::Unavailable(id) => unavailable.push(id),
                    SingleTargetOutcome::Cancelled(id) => unavailable.push(id),
                }
            }
            HandoffWaitEvent::Peer(maybe_peer) => {
                // Reentrant wakeup! Answer the incoming peer using our retained context without duplicating this actor.
                if let Some(peer_env) = maybe_peer {
                    inner.transition_wake(&spec.id);
                    messages.push(ChatMessage::user(format!(
                        "[Handoff from {}]: {}",
                        peer_env.from, peer_env.message
                    )));
                    let nested_out = run_agent_turn_boxed(
                        inner,
                        spec,
                        model,
                        in_proc_mcp,
                        external_clients,
                        all_tools,
                        messages,
                        inbox_rx,
                        cancel_rx,
                        false,
                        reentrant_depth + 1,
                    )
                    .await;
                    let content = nested_out.unwrap_or_default();
                    if let Some(tx) = peer_env.reply_tx {
                        let _ = tx.send(SingleTargetOutcome::Replied(HandoffReply {
                            agent: spec.id.clone(),
                            content,
                            continuity: ContinuityKind::Hot,
                        }));
                    }
                }
            }
        }
    }

    // Ensure actor is Running before returning tool result to its model loop.
    inner.transition_wake(&spec.id);

    let status = if cancelled {
        HandoffStatus::Cancelled
    } else if timed_out && replies.is_empty() {
        HandoffStatus::TimedOut
    } else if !replies.is_empty() && expired.is_empty() && unavailable.is_empty() && !timed_out {
        HandoffStatus::Replied
    } else if !replies.is_empty() {
        HandoffStatus::Partial
    } else if !expired.is_empty() {
        HandoffStatus::Expired
    } else {
        HandoffStatus::Unavailable
    };

    inner.record_event(EpisodeEventKind::HandoffResolved {
        call_id,
        from: spec.id.clone(),
        status,
        replied_count: replies.len(),
        expired_count: expired.len(),
    });

    HandoffOutput {
        status,
        replies,
        expired,
        unavailable,
        note: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mdp_llm::{MockModel, ToolCall, ToolChatResponse};
    use std::sync::atomic::AtomicUsize;

    fn test_config() -> EpisodeConfig {
        let mut cfg = EpisodeConfig::default_team();
        cfg.policy.initial_independent_turn = false;
        cfg.policy.default_agent_ttl_ms = 5_000;
        cfg.policy.episode_deadline_ms = 20_000;
        cfg.policy.synthesis_reserve_ms = 2_000;
        cfg
    }

    fn run_async<F: std::future::Future<Output = ()>>(fut: F) {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(fut);
    }

    #[test]
    fn reentrant_a_to_b_to_c_to_a_resumes_hot_without_duplication() {
        run_async(async {
        let mut cfg = test_config();
        cfg.initial_heads = vec![AgentId::from("primary")];
        cfg.policy.max_live_contexts = 4;

        let primary_calls = Arc::new(AtomicUsize::new(0));
        let p_calls = Arc::clone(&primary_calls);

        let mock = MockModel::new()
            .with_tool_handler(move |req| {
                let sys = req.messages.first().map(|m| m.content.as_str()).unwrap_or("");
                let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                if sys.contains("primary architect") {
                    let n = p_calls.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        // A calls handoff(critic, ...)
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "tc1".into(),
                                name: "handoff".into(),
                                arguments: json!({
                                    "target": "critic",
                                    "message": "check my plan",
                                    "wait": "reply"
                                }),
                            }],
                        ));
                    } else if last.contains("[Handoff from alternative]") {
                        // A wakes hot to answer C!
                        return Ok(ToolChatResponse::text("A-hot-answer-to-C"));
                    } else {
                        // A receives B's reply and finishes
                        return Ok(ToolChatResponse::text(format!("A-done with: {last}")));
                    }
                } else if sys.contains("adversarial critic") {
                    if last.contains("[Handoff from primary]") {
                        // B calls handoff(alternative, ...)
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "tc2".into(),
                                name: "handoff".into(),
                                arguments: json!({
                                    "target": "alternative",
                                    "message": "ask primary for clarification",
                                    "wait": "reply"
                                }),
                            }],
                        ));
                    } else {
                        return Ok(ToolChatResponse::text(format!("B-got: {last}")));
                    }
                } else if sys.contains("alternative framing") {
                    if last.contains("[Handoff from critic]") {
                        // C calls handoff(primary, ...) -> wakes A in place!
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "tc3".into(),
                                name: "handoff".into(),
                                arguments: json!({
                                    "target": "primary",
                                    "message": "clarify invariant",
                                    "wait": "reply"
                                }),
                            }],
                        ));
                    } else {
                        return Ok(ToolChatResponse::text(format!("C-got: {last}")));
                    }
                }
                Ok(ToolChatResponse::text("fallback"))
            })
            .with_chat_handler(|req| {
                let body = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                Ok(format!("SYNTH: {body}"))
            });

        let coord = EpisodeCoordinator::with_single_model(cfg, Arc::new(mock));
        let trace = coord
            .run_episode(EpisodeId::new("ep-cycle"), "Design a cache")
            .await
            .unwrap();

        assert!(trace.final_answer.contains("A-hot-answer-to-C"));
        assert!(trace.metrics.hot_resumes >= 1);
        // Primary was only spawned ONCE, never duplicated.
        let primary_spawns = trace
            .events
            .iter()
            .filter(|e| {
                matches!(
                    &e.event,
                    EpisodeEventKind::AgentSpawned { agent, .. } if agent.as_str() == "primary"
                )
            })
            .count();
        assert_eq!(primary_spawns, 1);
        });
    }

    #[test]
    fn capability_isolation_blocks_unlisted_tools() {
        run_async(async {
        let mut cfg = test_config();
        cfg.initial_heads = vec![AgentId::from("primary")];

        let primary_step = Arc::new(AtomicUsize::new(0));
        let p_step = Arc::clone(&primary_step);

        let mock = MockModel::new()
            .with_tool_handler(move |req| {
                let sys = req.messages.first().map(|m| m.content.as_str()).unwrap_or("");
                if sys.contains("primary architect") {
                    // Verify `calc` is NOT in primary's advertised tool list.
                    assert!(!req.tools.iter().any(|t| t.name == "calc"));
                    if p_step.fetch_add(1, Ordering::SeqCst) == 0 {
                        // Even if primary tries to call `calc`, MCP handler must reject it.
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "bad_tc".into(),
                                name: "calc".into(),
                                arguments: json!({ "expression": "2+2" }),
                            }],
                        ));
                    }
                    let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                    return Ok(ToolChatResponse::text(format!("primary saw: {last}")));
                }
                Ok(ToolChatResponse::text("ok"))
            })
            .with_chat_handler(|req| {
                Ok(req.messages.last().map(|m| m.content.clone()).unwrap_or_default())
            });

        let coord = EpisodeCoordinator::with_single_model(cfg, Arc::new(mock));
        let trace = coord
            .run_episode(EpisodeId::new("ep-iso"), "compute 2+2")
            .await
            .unwrap();
        assert!(trace.final_answer.contains("not in agent 'primary' capability set"));
        });
    }

    #[test]
    fn fanout_all_and_verifier_calc_tool() {
        run_async(async {
        let mut cfg = test_config();
        cfg.initial_heads = vec![AgentId::from("primary")];

        let primary_step = Arc::new(AtomicUsize::new(0));
        let p_step = Arc::clone(&primary_step);
        let verifier_step = Arc::new(AtomicUsize::new(0));
        let v_step = Arc::clone(&verifier_step);

        let mock = MockModel::new()
            .with_tool_handler(move |req| {
                let sys = req.messages.first().map(|m| m.content.as_str()).unwrap_or("");
                let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                if sys.contains("primary architect") {
                    if p_step.fetch_add(1, Ordering::SeqCst) == 0 {
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "fan".into(),
                                name: "handoff".into(),
                                arguments: json!({
                                    "target": ["critic", "verifier"],
                                    "message": "verify 6 * 7",
                                    "wait": "all"
                                }),
                            }],
                        ));
                    }
                    return Ok(ToolChatResponse::text(format!("primary-combined: {last}")));
                } else if sys.contains("adversarial critic") {
                    return Ok(ToolChatResponse::text("critic-ok"));
                } else if sys.contains("verify numeric") {
                    if v_step.fetch_add(1, Ordering::SeqCst) == 0 {
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "vc1".into(),
                                name: "calc".into(),
                                arguments: json!({ "expression": "6 * 7" }),
                            }],
                        ));
                    }
                    return Ok(ToolChatResponse::text(format!("verified: {last}")));
                }
                Ok(ToolChatResponse::text("ok"))
            })
            .with_chat_handler(|req| {
                Ok(req.messages.last().map(|m| m.content.clone()).unwrap_or_default())
            });

        let coord = EpisodeCoordinator::with_single_model(cfg, Arc::new(mock));
        let trace = coord
            .run_episode(EpisodeId::new("ep-fan"), "what is 6*7?")
            .await
            .unwrap();
        assert!(trace.final_answer.contains("42"));
        assert!(trace.final_answer.contains("critic-ok"));
        });
    }

    #[test]
    fn ttl_expiry_returns_expired_when_policy_return_expired() {
        run_async(async {
        tokio::time::pause();
        let mut cfg = test_config();
        cfg.initial_heads = vec![AgentId::from("primary"), AgentId::from("critic")];
        cfg.policy.default_agent_ttl_ms = 50;
        cfg.policy.expiry_policy = ExpiryPolicy::ReturnExpired;

        let p_step = Arc::new(AtomicUsize::new(0));
        let p_step_c = Arc::clone(&p_step);

        // Wrap a custom async ChatModel so primary sleeps past critic's 50ms TTL.
        struct DelayedMock {
            p_step: Arc<AtomicUsize>,
        }
        #[async_trait]
        impl ChatModel for DelayedMock {
            async fn chat(&self, req: ChatRequest) -> Result<String> {
                Ok(req.messages.last().map(|m| m.content.clone()).unwrap_or_default())
            }
            async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
                let sys = req.messages.first().map(|m| m.content.as_str()).unwrap_or("");
                if sys.contains("adversarial critic") {
                    return Ok(ToolChatResponse::text("critic-fast"));
                }
                if sys.contains("primary architect") {
                    if self.p_step.fetch_add(1, Ordering::SeqCst) == 0 {
                        tokio::time::sleep(Duration::from_millis(120)).await;
                        return Ok(ToolChatResponse::with_tool_calls(
                            None,
                            vec![ToolCall {
                                id: "ho1".into(),
                                name: "handoff".into(),
                                arguments: json!({
                                    "target": "critic",
                                    "message": "are you still hot?",
                                    "wait": "reply"
                                }),
                            }],
                        ));
                    }
                    let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                    return Ok(ToolChatResponse::text(format!("primary-saw: {last}")));
                }
                Ok(ToolChatResponse::text("ok"))
            }
        }

        let coord =
            EpisodeCoordinator::with_single_model(cfg, Arc::new(DelayedMock { p_step: p_step_c }));
        let trace = coord
            .run_episode(EpisodeId::new("ep-ttl"), "test ttl")
            .await
            .unwrap();
        assert!(trace.final_answer.contains("\"status\":\"expired\""));
        assert!(trace.metrics.expirations >= 1);
        });
    }

    #[test]
    fn initial_independent_turn_suppresses_handoff_on_turn_zero() {
        run_async(async {
            let mut cfg = test_config();
            cfg.initial_heads = vec![AgentId::from("primary")];
            cfg.policy.initial_independent_turn = true;

            let mock = MockModel::new()
                .with_tool_handler(|req| {
                    // Turn 0 must NOT advertise `handoff`.
                    assert!(!req.tools.iter().any(|t| t.name == "handoff"));
                    Ok(ToolChatResponse::text("independent-initial-thought"))
                })
                .with_chat_handler(|req| {
                    Ok(req.messages.last().map(|m| m.content.clone()).unwrap_or_default())
                });

            let coord = EpisodeCoordinator::with_single_model(cfg, Arc::new(mock));
            let trace = coord
                .run_episode(EpisodeId::new("ep-indep"), "brainstorm")
                .await
                .unwrap();
            assert!(trace.final_answer.contains("independent-initial-thought"));
        });
    }

    #[test]
    fn auto_cold_restart_respawns_expired_target() {
        run_async(async {
            tokio::time::pause();
            let mut cfg = test_config();
            cfg.initial_heads = vec![AgentId::from("primary"), AgentId::from("critic")];
            cfg.policy.default_agent_ttl_ms = 50;
            cfg.policy.expiry_policy = ExpiryPolicy::AutoColdRestart;

            let p_step = Arc::new(AtomicUsize::new(0));
            struct RestartMock {
                p_step: Arc<AtomicUsize>,
            }
            #[async_trait]
            impl ChatModel for RestartMock {
                async fn chat(&self, req: ChatRequest) -> Result<String> {
                    Ok(req.messages.last().map(|m| m.content.clone()).unwrap_or_default())
                }
                async fn chat_with_tools(&self, req: ToolChatRequest) -> Result<ToolChatResponse> {
                    let sys = req.messages.first().map(|m| m.content.as_str()).unwrap_or("");
                    if sys.contains("adversarial critic") {
                        return Ok(ToolChatResponse::text("critic-restarted-reply"));
                    }
                    if sys.contains("primary architect") {
                        if self.p_step.fetch_add(1, Ordering::SeqCst) == 0 {
                            tokio::time::sleep(Duration::from_millis(120)).await;
                            return Ok(ToolChatResponse::with_tool_calls(
                                None,
                                vec![ToolCall {
                                    id: "ho-cr".into(),
                                    name: "handoff".into(),
                                    arguments: json!({
                                        "target": "critic",
                                        "message": "please re-check",
                                        "wait": "reply"
                                    }),
                                }],
                            ));
                        }
                        let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                        return Ok(ToolChatResponse::text(format!("primary-got: {last}")));
                    }
                    Ok(ToolChatResponse::text("ok"))
                }
            }

            let coord = EpisodeCoordinator::with_single_model(cfg, Arc::new(RestartMock { p_step }));
            let trace = coord
                .run_episode(EpisodeId::new("ep-cr"), "test cold restart")
                .await
                .unwrap();
            assert!(trace.final_answer.contains("cold_restart"));
            assert!(trace.final_answer.contains("critic-restarted-reply"));
            assert!(trace.metrics.cold_restarts >= 1);
        });
    }

    #[test]
    fn sequential_debate_and_independent_modes_complete() {
        run_async(async {
            for mode in [
                OrchestrationMode::Independent,
                OrchestrationMode::SequentialDebate,
            ] {
                let mut cfg = test_config();
                cfg.mode = mode;
                let mock = MockModel::new()
                    .with_tool_handler(|req| {
                        let sys = req.messages.first().map(|m| m.content.as_str()).unwrap_or("");
                        Ok(ToolChatResponse::text(format!("reply-from:{}", &sys[..sys.len().min(20)])))
                    })
                    .with_chat_handler(|req| {
                        Ok(req.messages.last().map(|m| m.content.clone()).unwrap_or_default())
                    });
                let coord = EpisodeCoordinator::with_single_model(cfg, Arc::new(mock));
                let trace = coord
                    .run_episode(EpisodeId::new("ep-mode"), "compare approaches")
                    .await
                    .unwrap();
                assert_eq!(trace.mode, mode);
                assert_eq!(trace.branch_outputs.len(), 3);
            }
        });
    }
}
