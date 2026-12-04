#[path = "../config.rs"]
mod config;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use clap::{Parser, Subcommand};
use config::{ConfigManager, ConfigModelResolver};
use mdp_core::{EpisodeId, OrchestrationMode};
use mdp_llm::ToolDefinition;
use mdp_runtime::{serve_mcp_stream, EpisodeCoordinator, McpToolHandler};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::io::BufReader;

#[derive(Debug, Parser)]
#[command(name = "mdp-mcp", about = "Stdio MCP server exposing Live Inference Handoff episodes")]
struct Cli {
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[arg(long, global = true)]
    model: Option<String>,
    #[arg(long, global = true)]
    record_llm: Option<PathBuf>,
    #[arg(long, global = true)]
    replay_llm: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Serve MCP over stdin/stdout (newline-delimited JSON-RPC 2.0).
    Serve,
}

struct MdpExternalMcpHandler {
    cfg_mgr: ConfigManager,
    resolver: Arc<ConfigModelResolver>,
    ep_counter: AtomicU64,
}

#[async_trait]
impl McpToolHandler for MdpExternalMcpHandler {
    async fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "run_episode".into(),
            description: "Run a bounded multi-agent Live Inference Handoff reasoning episode and return the synthesized answer and metrics.".into(),
            input_schema: json!({
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string" },
                    "mode": {
                        "type": "string",
                        "enum": ["live_handoff", "independent", "sequential_debate", "manager_worker"],
                        "default": "live_handoff"
                    },
                    "episode_ttl_ms": { "type": "integer" },
                    "agent_ttl_ms": { "type": "integer" },
                    "max_live_contexts": { "type": "integer" }
                }
            }),
        }]
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value> {
        if name != "run_episode" {
            return Err(anyhow!("unknown tool '{name}'"));
        }
        let prompt = arguments
            .get("prompt")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("run_episode requires string 'prompt'"))?;

        let mut ep_cfg = self.cfg_mgr.build_episode_config();
        if let Some(m) = arguments.get("mode").and_then(|v| v.as_str()) {
            ep_cfg.mode = match m {
                "independent" => OrchestrationMode::Independent,
                "sequential_debate" => OrchestrationMode::SequentialDebate,
                "manager_worker" => OrchestrationMode::ManagerWorker,
                _ => OrchestrationMode::LiveHandoff,
            };
        }
        if let Some(ms) = arguments.get("episode_ttl_ms").and_then(|v| v.as_u64()) {
            ep_cfg.policy.episode_deadline_ms = ms;
        }
        if let Some(ms) = arguments.get("agent_ttl_ms").and_then(|v| v.as_u64()) {
            ep_cfg.policy.default_agent_ttl_ms = ms;
        }
        if let Some(n) = arguments.get("max_live_contexts").and_then(|v| v.as_u64()) {
            ep_cfg.policy.max_live_contexts = n as usize;
        }

        let seq = self.ep_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let resolver = Arc::clone(&self.resolver) as Arc<dyn mdp_runtime::ModelResolver>;
        let coord = EpisodeCoordinator::new(ep_cfg, resolver);
        let trace = coord
            .run_episode(EpisodeId::new(format!("mcp-ep-{seq}")), prompt)
            .await?;
        Ok(serde_json::to_value(&trace)?)
    }
}

fn main() -> Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main())
}

async fn async_main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Serve => {
            let cfg_mgr = ConfigManager::load(cli.config.as_deref())?;
            let resolver = Arc::new(ConfigModelResolver::new(
                cfg_mgr.clone(),
                cli.model.as_deref(),
                cli.record_llm,
                cli.replay_llm,
            )?);
            let handler = Arc::new(MdpExternalMcpHandler {
                cfg_mgr,
                resolver,
                ep_counter: AtomicU64::new(0),
            });
            let stdin = BufReader::new(tokio::io::stdin());
            let stdout = tokio::io::stdout();
            serve_mcp_stream(stdin, stdout, handler).await?;
        }
    }
    Ok(())
}
