use anyhow::{anyhow, Context, Result};
use mdp_core::{
    AgentId, AgentSpec, EpisodeConfig, EpisodePolicy, ExpiryPolicy, ExternalMcpServerSpec,
    OrchestrationMode,
};
use mdp_llm::{
    ChatModel, ModelSpec, ProviderConfig, ProviderKind, ProviderModel, RecordingModel, ReplayModel,
};
use mdp_runtime::ModelResolver;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderEntryConfig {
    #[serde(rename = "apiKey")]
    pub api_key: Option<String>,
    #[serde(rename = "baseUrl")]
    pub base_url: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MdpFileConfig {
    pub model: Option<String>,
    #[serde(rename = "chatMaxBytes")]
    pub chat_max_bytes: Option<usize>,
    #[serde(default)]
    pub provider: BTreeMap<String, ProviderEntryConfig>,
    pub episode: Option<EpisodeOverrideConfig>,
    #[serde(default)]
    pub agents: Vec<AgentSpec>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodeOverrideConfig {
    pub initial_heads: Option<Vec<AgentId>>,
    pub max_live_contexts: Option<usize>,
    pub default_agent_ttl_ms: Option<u64>,
    pub episode_deadline_ms: Option<u64>,
    pub synthesis_reserve_ms: Option<u64>,
    pub max_tool_rounds: Option<usize>,
    pub max_handoffs: Option<usize>,
    pub initial_independent_turn: Option<bool>,
    pub expiry_policy: Option<ExpiryPolicy>,
    pub allow_lazy_spawn: Option<bool>,
    pub enable_cache_hints: Option<bool>,
    pub mode: Option<OrchestrationMode>,
}

/// Manages global (`~/.config/mdp/config.toml`) and project-local (`.mdp.toml`) configuration
/// with credential precedence matching `arch.md §2.C`:
/// CLI overrides -> environment variables -> project `.mdp.toml` -> global `config.toml`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ConfigManager {
    pub global_path: PathBuf,
    pub local_path: PathBuf,
    pub merged: MdpFileConfig,
}

impl ConfigManager {
    pub fn load(explicit_config: Option<&Path>) -> Result<Self> {
        let global_path = xdg_home::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".config")
            .join("mdp")
            .join("config.toml");
        let local_path = explicit_config
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".mdp.toml"));

        let mut merged = MdpFileConfig::default();
        if global_path.exists() {
            let g = parse_toml_config(&global_path)?;
            merge_file_config(&mut merged, g);
        }
        if local_path.exists() {
            let l = parse_toml_config(&local_path)?;
            merge_file_config(&mut merged, l);
        }

        Ok(Self {
            global_path,
            local_path,
            merged,
        })
    }

    pub fn resolve_model_spec(&self, cli_model: Option<&str>) -> Result<ModelSpec> {
        let raw = cli_model
            .map(|s| s.to_string())
            .or_else(|| std::env::var("MDP_MODEL").ok())
            .or_else(|| self.merged.model.clone())
            .unwrap_or_else(|| "anthropic::claude-sonnet-4-5".to_string());
        ModelSpec::parse(&raw)
    }

    pub fn resolve_provider_config(&self, kind: ProviderKind) -> ProviderConfig {
        let file_entry = self.merged.provider.get(kind.as_str());
        let (env_key, env_base) = match kind {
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

        ProviderConfig {
            api_key: env_key.or_else(|| file_entry.and_then(|e| e.api_key.clone())),
            base_url: env_base.or_else(|| file_entry.and_then(|e| e.base_url.clone())),
            ..Default::default()
        }
    }

    pub fn build_episode_config(&self) -> EpisodeConfig {
        let mut cfg = EpisodeConfig::default_team();
        if !self.merged.agents.is_empty() {
            cfg.agents = self.merged.agents.clone();
        }
        if let Some(ep) = &self.merged.episode {
            if let Some(heads) = &ep.initial_heads {
                cfg.initial_heads = heads.clone();
            }
            apply_policy_overrides(&mut cfg.policy, ep);
            if let Some(m) = ep.mode {
                cfg.mode = m;
            }
        }
        cfg
    }
}

fn apply_policy_overrides(policy: &mut EpisodePolicy, ov: &EpisodeOverrideConfig) {
    if let Some(v) = ov.max_live_contexts {
        policy.max_live_contexts = v;
    }
    if let Some(v) = ov.default_agent_ttl_ms {
        policy.default_agent_ttl_ms = v;
    }
    if let Some(v) = ov.episode_deadline_ms {
        policy.episode_deadline_ms = v;
    }
    if let Some(v) = ov.synthesis_reserve_ms {
        policy.synthesis_reserve_ms = v;
    }
    if let Some(v) = ov.max_tool_rounds {
        policy.max_tool_rounds = v;
    }
    if let Some(v) = ov.max_handoffs {
        policy.max_handoffs = v;
    }
    if let Some(v) = ov.initial_independent_turn {
        policy.initial_independent_turn = v;
    }
    if let Some(v) = ov.expiry_policy {
        policy.expiry_policy = v;
    }
    if let Some(v) = ov.allow_lazy_spawn {
        policy.allow_lazy_spawn = v;
    }
    if let Some(v) = ov.enable_cache_hints {
        policy.enable_cache_hints = v;
    }
}

fn merge_file_config(base: &mut MdpFileConfig, overlay: MdpFileConfig) {
    if overlay.model.is_some() {
        base.model = overlay.model;
    }
    if overlay.chat_max_bytes.is_some() {
        base.chat_max_bytes = overlay.chat_max_bytes;
    }
    for (k, v) in overlay.provider {
        let entry = base.provider.entry(k).or_default();
        if v.api_key.is_some() {
            entry.api_key = v.api_key;
        }
        if v.base_url.is_some() {
            entry.base_url = v.base_url;
        }
    }
    if overlay.episode.is_some() {
        base.episode = overlay.episode;
    }
    if !overlay.agents.is_empty() {
        base.agents = overlay.agents;
    }
}

/// Parses TOML using `toml_edit::Document` -> `serde_json::Value` -> `MdpFileConfig`
/// so we stay strictly within the workspace's existing dependencies.
pub fn parse_toml_config(path: &Path) -> Result<MdpFileConfig> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading config file {}", path.display()))?;
    let doc: toml_edit::Document = raw
        .parse()
        .with_context(|| format!("parsing TOML in {}", path.display()))?;
    let val = toml_item_to_json(doc.as_item());
    serde_json::from_value(val).with_context(|| format!("decoding config schema in {}", path.display()))
}

fn toml_item_to_json(item: &toml_edit::Item) -> serde_json::Value {
    match item {
        toml_edit::Item::None => serde_json::Value::Null,
        toml_edit::Item::Value(v) => toml_value_to_json(v),
        toml_edit::Item::Table(t) => {
            let mut map = serde_json::Map::new();
            for (k, v) in t.iter() {
                map.insert(k.to_string(), toml_item_to_json(v));
            }
            serde_json::Value::Object(map)
        }
        toml_edit::Item::ArrayOfTables(arr) => {
            let mut out = Vec::new();
            for t in arr.iter() {
                let mut map = serde_json::Map::new();
                for (k, v) in t.iter() {
                    map.insert(k.to_string(), toml_item_to_json(v));
                }
                out.push(serde_json::Value::Object(map));
            }
            serde_json::Value::Array(out)
        }
    }
}

fn toml_value_to_json(val: &toml_edit::Value) -> serde_json::Value {
    match val {
        toml_edit::Value::String(s) => serde_json::Value::String(s.value().clone()),
        toml_edit::Value::Integer(i) => serde_json::Value::Number((*i.value()).into()),
        toml_edit::Value::Float(f) => serde_json::Number::from_f64(*f.value())
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        toml_edit::Value::Boolean(b) => serde_json::Value::Bool(*b.value()),
        toml_edit::Value::Datetime(d) => serde_json::Value::String(d.value().to_string()),
        toml_edit::Value::Array(a) => {
            serde_json::Value::Array(a.iter().map(toml_value_to_json).collect())
        }
        toml_edit::Value::InlineTable(t) => {
            let mut map = serde_json::Map::new();
            for (k, v) in t.iter() {
                map.insert(k.to_string(), toml_value_to_json(v));
            }
            serde_json::Value::Object(map)
        }
    }
}

pub struct ConfigModelResolver {
    cfg: ConfigManager,
    default_spec: ModelSpec,
    record_path: Option<PathBuf>,
    replay_model: Option<Arc<ReplayModel>>,
}

impl ConfigModelResolver {
    pub fn new(
        cfg: ConfigManager,
        cli_model: Option<&str>,
        record_path: Option<PathBuf>,
        replay_path: Option<PathBuf>,
    ) -> Result<Self> {
        let default_spec = cfg.resolve_model_spec(cli_model)?;
        let replay_model = match replay_path {
            Some(p) => Some(Arc::new(ReplayModel::from_file(p)?)),
            None => None,
        };
        Ok(Self {
            cfg,
            default_spec,
            record_path,
            replay_model,
        })
    }
}

impl ModelResolver for ConfigModelResolver {
    fn resolve(&self, model_override: Option<&str>) -> Result<Arc<dyn ChatModel>> {
        if let Some(replay) = &self.replay_model {
            return Ok(Arc::clone(replay) as Arc<dyn ChatModel>);
        }
        let spec = match model_override {
            Some(raw) => ModelSpec::parse(raw)?,
            None => self.default_spec.clone(),
        };
        let prov_cfg = self.cfg.resolve_provider_config(spec.provider);
        let provider = ProviderModel::new(spec, prov_cfg)?;
        if let Some(rec_path) = &self.record_path {
            let rec = RecordingModel::new(provider, rec_path)
                .map_err(|e| anyhow!("initializing cassette recorder: {e}"))?;
            Ok(Arc::new(rec) as Arc<dyn ChatModel>)
        } else {
            Ok(Arc::new(provider) as Arc<dyn ChatModel>)
        }
    }
}

#[allow(dead_code)]
fn _assert_external_spec_reexport(_: ExternalMcpServerSpec) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_research_team_toml() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/research-team.toml");
        let parsed = parse_toml_config(&path).unwrap();
        assert_eq!(parsed.model.as_deref(), Some("anthropic::claude-sonnet-4-5"));
        assert_eq!(parsed.agents.len(), 4);
        assert_eq!(
            parsed.episode.as_ref().unwrap().max_live_contexts,
            Some(4)
        );
    }
}
