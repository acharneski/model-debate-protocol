use crate::types::AgentId;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuationState {
    Unstarted,
    Running,
    Waiting,
    Done,
    Expired,
}

impl ContinuationState {
    pub fn is_live(self) -> bool {
        matches!(self, Self::Running | Self::Waiting)
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Expired)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum StateError {
    #[error("agent '{0}' is already live in state {1:?}; duplicate continuation forbidden")]
    DuplicateLiveContinuation(AgentId, ContinuationState),
    #[error("invalid transition for agent '{0}': {1:?} -> {2:?}")]
    InvalidTransition(AgentId, ContinuationState, ContinuationState),
    #[error("max_live_contexts ({0}) reached")]
    MaxLiveContextsReached(usize),
    #[error("unknown agent '{0}'")]
    UnknownAgent(AgentId),
}

/// Pure deterministic state tracker enforcing the required invariants from `idea.md §10.2`.
#[derive(Debug, Clone)]
pub struct EpisodeStateTracker {
    max_live_contexts: usize,
    states: IndexMap<AgentId, ContinuationState>,
    peak_live_contexts: usize,
    wait_graph: WaitGraph,
}

impl EpisodeStateTracker {
    pub fn new(agents: impl IntoIterator<Item = AgentId>, max_live_contexts: usize) -> Self {
        let mut states = IndexMap::new();
        for id in agents {
            states.insert(id, ContinuationState::Unstarted);
        }
        Self {
            max_live_contexts,
            states,
            peak_live_contexts: 0,
            wait_graph: WaitGraph::default(),
        }
    }

    pub fn state(&self, id: &AgentId) -> Option<ContinuationState> {
        self.states.get(id).copied()
    }

    pub fn live_count(&self) -> usize {
        self.states.values().filter(|s| s.is_live()).count()
    }

    pub fn peak_live_contexts(&self) -> usize {
        self.peak_live_contexts
    }

    pub fn all_states(&self) -> &IndexMap<AgentId, ContinuationState> {
        &self.states
    }

    pub fn wait_graph(&self) -> &WaitGraph {
        &self.wait_graph
    }

    pub fn wait_graph_mut(&mut self) -> &mut WaitGraph {
        &mut self.wait_graph
    }

    /// Transitions an `Unstarted` (or `Expired` on cold restart) agent into `Running`.
    pub fn spawn(&mut self, id: &AgentId, allow_cold_restart: bool) -> Result<(), StateError> {
        let cur = *self
            .states
            .get(id)
            .ok_or_else(|| StateError::UnknownAgent(id.clone()))?;
        match cur {
            ContinuationState::Running | ContinuationState::Waiting => {
                return Err(StateError::DuplicateLiveContinuation(id.clone(), cur));
            }
            ContinuationState::Expired if !allow_cold_restart => {
                return Err(StateError::InvalidTransition(
                    id.clone(),
                    cur,
                    ContinuationState::Running,
                ));
            }
            ContinuationState::Done if !allow_cold_restart => {
                return Err(StateError::InvalidTransition(
                    id.clone(),
                    cur,
                    ContinuationState::Running,
                ));
            }
            _ => {}
        }
        if self.live_count() >= self.max_live_contexts {
            return Err(StateError::MaxLiveContextsReached(self.max_live_contexts));
        }
        self.states.insert(id.clone(), ContinuationState::Running);
        let live = self.live_count();
        if live > self.peak_live_contexts {
            self.peak_live_contexts = live;
        }
        Ok(())
    }

    /// Transitions `Running -> Waiting`.
    pub fn suspend(&mut self, id: &AgentId) -> Result<(), StateError> {
        let cur = *self
            .states
            .get(id)
            .ok_or_else(|| StateError::UnknownAgent(id.clone()))?;
        if cur != ContinuationState::Running {
            return Err(StateError::InvalidTransition(
                id.clone(),
                cur,
                ContinuationState::Waiting,
            ));
        }
        self.states.insert(id.clone(), ContinuationState::Waiting);
        Ok(())
    }

    /// Transitions `Waiting -> Running` (in-place resume, no duplicate continuation).
    pub fn wake(&mut self, id: &AgentId) -> Result<(), StateError> {
        let cur = *self
            .states
            .get(id)
            .ok_or_else(|| StateError::UnknownAgent(id.clone()))?;
        if cur != ContinuationState::Waiting {
            return Err(StateError::InvalidTransition(
                id.clone(),
                cur,
                ContinuationState::Running,
            ));
        }
        self.states.insert(id.clone(), ContinuationState::Running);
        Ok(())
    }

    /// Transitions `Running | Waiting -> Done`.
    pub fn finish(&mut self, id: &AgentId) -> Result<(), StateError> {
        let cur = *self
            .states
            .get(id)
            .ok_or_else(|| StateError::UnknownAgent(id.clone()))?;
        if !cur.is_live() {
            return Err(StateError::InvalidTransition(
                id.clone(),
                cur,
                ContinuationState::Done,
            ));
        }
        self.states.insert(id.clone(), ContinuationState::Done);
        self.wait_graph.clear_caller(id);
        Ok(())
    }

    /// Transitions `Running | Waiting -> Expired`.
    pub fn expire(&mut self, id: &AgentId) -> Result<(), StateError> {
        let cur = *self
            .states
            .get(id)
            .ok_or_else(|| StateError::UnknownAgent(id.clone()))?;
        if !cur.is_live() {
            return Err(StateError::InvalidTransition(
                id.clone(),
                cur,
                ContinuationState::Expired,
            ));
        }
        self.states.insert(id.clone(), ContinuationState::Expired);
        self.wait_graph.clear_caller(id);
        Ok(())
    }
}

/// Tracks directed `caller -> waiting_on_targets` edges to detect mutual wait cycles.
#[derive(Debug, Default, Clone)]
pub struct WaitGraph {
    edges: HashMap<AgentId, HashSet<AgentId>>,
}

impl WaitGraph {
    pub fn add_wait(&mut self, caller: &AgentId, target: &AgentId) {
        self.edges
            .entry(caller.clone())
            .or_default()
            .insert(target.clone());
    }

    pub fn remove_wait(&mut self, caller: &AgentId, target: &AgentId) {
        if let Some(set) = self.edges.get_mut(caller) {
            set.remove(target);
            if set.is_empty() {
                self.edges.remove(caller);
            }
        }
    }

    pub fn clear_caller(&mut self, caller: &AgentId) {
        self.edges.remove(caller);
    }

    /// Returns `true` if `target` already transitively waits on `caller`.
    pub fn would_cycle(&self, caller: &AgentId, target: &AgentId) -> bool {
        if caller == target {
            return true;
        }
        let mut stack = vec![target];
        let mut visited = HashSet::new();
        while let Some(node) = stack.pop() {
            if !visited.insert(node) {
                continue;
            }
            if let Some(nexts) = self.edges.get(node) {
                if nexts.contains(caller) {
                    return true;
                }
                for n in nexts {
                    stack.push(n);
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_single_live_continuation_and_bounds() {
        let a = AgentId::from("a");
        let b = AgentId::from("b");
        let c = AgentId::from("c");
        let mut t = EpisodeStateTracker::new([a.clone(), b.clone(), c.clone()], 2);

        t.spawn(&a, false).unwrap();
        assert_eq!(
            t.spawn(&a, false),
            Err(StateError::DuplicateLiveContinuation(
                a.clone(),
                ContinuationState::Running
            ))
        );

        t.suspend(&a).unwrap();
        assert_eq!(t.state(&a), Some(ContinuationState::Waiting));

        t.spawn(&b, false).unwrap();
        assert_eq!(t.live_count(), 2);
        assert_eq!(t.peak_live_contexts(), 2);
        assert_eq!(t.spawn(&c, false), Err(StateError::MaxLiveContextsReached(2)));

        // Waking A does not count as a new live context.
        t.wake(&a).unwrap();
        assert_eq!(t.state(&a), Some(ContinuationState::Running));

        // Expiring B frees a slot for C.
        t.expire(&b).unwrap();
        assert_eq!(t.live_count(), 1);
        t.spawn(&c, false).unwrap();
        assert_eq!(t.live_count(), 2);
    }

    #[test]
    fn wait_graph_detects_transitive_cycles() {
        let a = AgentId::from("a");
        let b = AgentId::from("b");
        let c = AgentId::from("c");
        let mut g = WaitGraph::default();
        g.add_wait(&a, &b);
        g.add_wait(&b, &c);
        assert!(g.would_cycle(&c, &a));
        assert!(g.would_cycle(&a, &a));
        assert!(g.would_cycle(&c, &b));
    }

    #[test]
    fn wait_graph_allows_acyclic_edges() {
        let a = AgentId::from("a");
        let b = AgentId::from("b");
        let c = AgentId::from("c");
        let mut g = WaitGraph::default();
        g.add_wait(&a, &b);
        assert!(!g.would_cycle(&b, &c));
        g.add_wait(&b, &c);
        assert!(g.would_cycle(&c, &a));
        g.remove_wait(&a, &b);
        assert!(!g.would_cycle(&c, &a));
    }
}
