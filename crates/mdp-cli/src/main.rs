mod config;
mod eval;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use config::{ConfigManager, ConfigModelResolver};
use mdp_core::{EpisodeId, EpisodeTrace, ExpiryPolicy, OrchestrationMode};
use mdp_llm::ProviderKind;
use mdp_runtime::EpisodeCoordinator;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Parser)]
#[command(
    name = "mdp",
    about = "Model Debate Protocol — Live Inference Handoff runtime & evaluation CLI"
)]
struct Cli {
    /// Path to a project TOML config file (defaults to .mdp.toml if present).
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Default model spec (e.g. anthropic::claude-sonnet-4-5, gemini-2.5-pro, ollama::qwen2.5:14b).
    #[arg(long, global = true)]
    model: Option<String>,

    /// Record all LLM calls to a JSONL cassette file.
    #[arg(long, global = true)]
    record_llm: Option<PathBuf>,

    /// Replay LLM calls deterministically from a JSONL cassette file.
    #[arg(long, global = true)]
    replay_llm: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMode {
    LiveHandoff,
    Independent,
    SequentialDebate,
    ManagerWorker,
}

impl From<CliMode> for OrchestrationMode {
    fn from(m: CliMode) -> Self {
        match m {
            CliMode::LiveHandoff => Self::LiveHandoff,
            CliMode::Independent => Self::Independent,
            CliMode::SequentialDebate => Self::SequentialDebate,
            CliMode::ManagerWorker => Self::ManagerWorker,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliExpiryPolicy {
    ReturnExpired,
    AutoColdRestart,
}

impl From<CliExpiryPolicy> for ExpiryPolicy {
    fn from(p: CliExpiryPolicy) -> Self {
        match p {
            CliExpiryPolicy::ReturnExpired => Self::ReturnExpired,
            CliExpiryPolicy::AutoColdRestart => Self::AutoColdRestart,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a bounded multi-agent reasoning episode.
    Run {
        prompt: String,
        #[arg(long, value_enum)]
        mode: Option<CliMode>,
        #[arg(long)]
        episode_ttl_ms: Option<u64>,
        #[arg(long)]
        agent_ttl_ms: Option<u64>,
        #[arg(long)]
        max_live: Option<usize>,
        #[arg(long, value_enum)]
        expiry_policy: Option<CliExpiryPolicy>,
        /// Write full structured EpisodeTrace JSON to a file.
        #[arg(long)]
        trace_out: Option<PathBuf>,
        /// Output full EpisodeTrace JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Compare independent, sequential_debate, manager_worker, and live_handoff baselines.
    Eval {
        prompt: String,
        #[arg(long)]
        json: bool,
    },
    /// Render a saved EpisodeTrace JSON file as a human-readable timeline.
    Trace {
        path: PathBuf,
    },
    /// Show resolved model and provider configuration (API keys redacted).
    Config,
}

fn main() -> Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main())
}

async fn async_main() -> Result<()> {
    let cli = Cli::parse();
    let cfg_mgr = ConfigManager::load(cli.config.as_deref())?;

    match cli.command {
        Commands::Run {
            prompt,
            mode,
            episode_ttl_ms,
            agent_ttl_ms,
            max_live,
            expiry_policy,
            trace_out,
            json,
        } => {
            let mut ep_cfg = cfg_mgr.build_episode_config();
            if let Some(m) = mode {
                ep_cfg.mode = m.into();
            }
            if let Some(ms) = episode_ttl_ms {
                ep_cfg.policy.episode_deadline_ms = ms;
            }
            if let Some(ms) = agent_ttl_ms {
                ep_cfg.policy.default_agent_ttl_ms = ms;
            }
            if let Some(n) = max_live {
                ep_cfg.policy.max_live_contexts = n;
            }
            if let Some(ep) = expiry_policy {
                ep_cfg.policy.expiry_policy = ep.into();
            }

            let resolver = Arc::new(ConfigModelResolver::new(
                cfg_mgr,
                cli.model.as_deref(),
                cli.record_llm,
                cli.replay_llm,
            )?);
            let coord = EpisodeCoordinator::new(ep_cfg, resolver);
            let trace = coord
                .run_episode(EpisodeId::new("ep-cli"), prompt)
                .await?;

            if let Some(out_path) = trace_out {
                std::fs::write(&out_path, serde_json::to_string_pretty(&trace)?)?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&trace)?);
            } else {
                println!("{}", trace.final_answer);
                eprintln!(
                    "\n[mdp] mode={:?} wall={}ms handoffs={} hot_resumes={} cold_restarts={} expirations={} peak_live={} tokens=({} in / {} out / {} cached)",
                    trace.mode,
                    trace.metrics.wall_time_ms,
                    trace.metrics.total_handoffs,
                    trace.metrics.hot_resumes,
                    trace.metrics.cold_restarts,
                    trace.metrics.expirations,
                    trace.metrics.peak_live_contexts,
                    trace.metrics.input_tokens,
                    trace.metrics.output_tokens,
                    trace.metrics.cached_input_tokens
                );
            }
        }
        Commands::Eval { prompt, json } => {
            let ep_cfg = cfg_mgr.build_episode_config();
            let resolver = Arc::new(ConfigModelResolver::new(
                cfg_mgr,
                cli.model.as_deref(),
                cli.record_llm,
                cli.replay_llm,
            )?);
            let rows = eval::run_eval_suite(ep_cfg, resolver, &prompt).await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                print!("{}", eval::format_eval_markdown(&rows));
            }
        }
        Commands::Trace { path } => {
            let raw = std::fs::read_to_string(&path)?;
            let trace: EpisodeTrace = serde_json::from_str(&raw)?;
            println!(
                "Episode: {} (mode: {:?}, wall: {}ms, peak_live: {})",
                trace.episode_id,
                trace.mode,
                trace.metrics.wall_time_ms,
                trace.metrics.peak_live_contexts
            );
            println!("Prompt: {}\n", trace.prompt);
            for ev in &trace.events {
                println!(
                    "  #{:03} +{:<6}ms {:?}",
                    ev.seq, ev.elapsed_ms, ev.event
                );
            }
            println!("\nFinal Answer:\n{}", trace.final_answer);
        }
        Commands::Config => {
            let spec = cfg_mgr.resolve_model_spec(cli.model.as_deref())?;
            println!("Default model: {}", spec.canonical());
            println!("Global config: {}", cfg_mgr.global_path.display());
            println!("Local config:  {}", cfg_mgr.local_path.display());
            for kind in [
                ProviderKind::Anthropic,
                ProviderKind::Gemini,
                ProviderKind::OpenAi,
                ProviderKind::OpenRouter,
                ProviderKind::Ollama,
            ] {
                let pc = cfg_mgr.resolve_provider_config(kind);
                let key_status = if pc.api_key.is_some() {
                    "configured"
                } else {
                    "unset"
                };
                let base = pc.base_url.as_deref().unwrap_or("(default)");
                println!("  {:<11} api_key={:<10} base_url={}", kind.as_str(), key_status, base);
            }
        }
    }

    Ok(())
}
