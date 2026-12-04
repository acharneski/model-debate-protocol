use anyhow::Result;
use mdp_core::{EpisodeConfig, EpisodeId, EpisodeMetrics, OrchestrationMode};
use mdp_runtime::{EpisodeCoordinator, ModelResolver};
use serde::Serialize;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize)]
pub struct EvalRow {
    pub mode: OrchestrationMode,
    pub metrics: EpisodeMetrics,
    pub answer_preview: String,
}

pub async fn run_eval_suite(
    base_config: EpisodeConfig,
    resolver: Arc<dyn ModelResolver>,
    prompt: &str,
) -> Result<Vec<EvalRow>> {
    let modes = [
        OrchestrationMode::Independent,
        OrchestrationMode::SequentialDebate,
        OrchestrationMode::ManagerWorker,
        OrchestrationMode::LiveHandoff,
    ];

    let mut rows = Vec::new();
    for mode in modes {
        let mut cfg = base_config.clone();
        cfg.mode = mode;
        let coord = EpisodeCoordinator::new(cfg, Arc::clone(&resolver));
        let ep_id = EpisodeId::new(format!("eval-{mode:?}").to_ascii_lowercase());
        let trace = coord.run_episode(ep_id, prompt).await?;
        let preview = trace
            .final_answer
            .chars()
            .take(80)
            .collect::<String>()
            .replace('\n', " ");
        rows.push(EvalRow {
            mode,
            metrics: trace.metrics,
            answer_preview: preview,
        });
    }
    Ok(rows)
}

pub fn format_eval_markdown(rows: &[EvalRow]) -> String {
    let mut out = String::new();
    out.push_str(
        "| Mode | Wall (ms) | In Tok | Out Tok | Cached Tok | Handoffs | Hot Resumes | Cold Restarts | Expirations | Peak Live |\n",
    );
    out.push_str(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for r in rows {
        let m = &r.metrics;
        out.push_str(&format!(
            "| {:?} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            r.mode,
            m.wall_time_ms,
            m.input_tokens,
            m.output_tokens,
            m.cached_input_tokens,
            m.total_handoffs,
            m.hot_resumes,
            m.cold_restarts,
            m.expirations,
            m.peak_live_contexts
        ));
    }
    out
}
