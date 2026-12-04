# Model Debate Protocol (`mdp`)

**Live Inference Handoff** — a bounded MCP coordination runtime in Rust for concurrent, resumable multi-agent reasoning inside a single user turn.

> **Mental model:** *Deterministic breadth at the start, opportunistic specialization in the middle, hard temporal collapse at the end.*

---

## Core Idea

Instead of treating every agent-to-agent call as a fresh stateless invocation (or transferring conversation ownership sequentially), `mdp` keeps a small, explicitly bounded set of agent continuations concurrently alive for a short TTL:

- **Deterministic fan-out**: An episode starts multiple independent reasoning heads concurrently (e.g., `primary`, `critic`, `alternative`), optionally suppressing cross-talk on turn 0 (`initial_independent_turn`) so no single hypothesis dominates early.
- **In-place resume via `handoff`**: Calling `handoff(target, message, wait)` wakes a suspended (`WAITING`) peer continuation in its retained context rather than spawning a duplicate. Reentrant chains like `A → B → C → A` resume `A` in place without deadlocking.
- **Capability asymmetry**: Every agent gets `handoff` (and `list_peers`), while non-handoff MCP tools (`calc`, `note_write`, `note_read`, or external stdio MCP servers) are strictly isolated to each agent's own capability set.
- **Bounded lifetimes**: `max_live_contexts`, per-agent `ttl_ms`, and an outer `episode_deadline_ms` with a reserved synthesis window guarantee hard temporal collapse into a final answer. Expiration is normal behavior (`return_expired` or `auto_cold_restart`).

See [idea.md](idea.md) for the full protocol sketch and [plan.md](plan.md) for the implementation design.

---

## Workspace Layout

| Crate | Role |
| :--- | :--- |
| [`crates/mdp-core`](crates/mdp-core) | Pure deterministic protocol types, `EpisodeStateTracker` & `WaitGraph` invariant enforcement, MCP JSON Schemas (`handoff`, `list_peers`), and `EpisodeTrace` / `EpisodeMetrics`. |
| [`crates/mdp-llm`](crates/mdp-llm) | Multi-provider LLM client (`Anthropic`, `Gemini`, `OpenAI`, `OpenRouter`, `Ollama`), `ModelSpec` parsing, prompt-cache / `keep_alive` hints, and SHA-256 JSONL cassette `RecordingModel` / `ReplayModel` / `MockModel`. |
| [`crates/mdp-runtime`](crates/mdp-runtime) | `EpisodeCoordinator`, `ContinuationActor`, per-agent in-process (`tokio::io::duplex`) and external stdio MCP clients, TTL/deadline lifecycle, and 4 orchestration modes (`live_handoff`, `independent`, `sequential_debate`, `manager_worker`). |
| [`crates/mdp-cli`](crates/mdp-cli) | `mdp` CLI (`run`, `eval`, `trace`, `config`), `mdp-mcp` stdio MCP server (`serve`), and TOML/env config loader. |

---

## Quick Start

### Build & Test

Requires Rust 1.80+.

```bash
cargo test --workspace
cargo build --workspace
```

### Configure a Provider

Set one of the standard provider environment variables (or configure `~/.config/mdp/config.toml` / `.mdp.toml`):

| Provider | Environment Variables | Example `--model` |
| :--- | :--- | :--- |
| Anthropic | `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` | `anthropic::claude-sonnet-4-5` (or `claude-*`) |
| Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY`, `GEMINI_BASE_URL` | `gemini::gemini-2.5-pro` (or `gemini-*`) |
| OpenAI | `OPENAI_API_KEY`, `OPENAI_BASE_URL` | `openai::gpt-4.1` (or `gpt-*`, `o1*`, `o3*`, `o4*`) |
| OpenRouter | `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL` | `openrouter::anthropic/claude-sonnet-4-5` |
| Ollama | `OLLAMA_HOST` | `ollama::qwen2.5:14b` |

Verify resolved config (API keys are redacted):

```bash
cargo run --bin mdp -- --config examples/research-team.toml config
```

### Run an Episode

```bash
# Run with the example capability-asymmetric team, saving both a trace and a replayable cassette
cargo run --bin mdp -- \
  --config examples/research-team.toml \
  --record-llm /tmp/episode.jsonl \
  run \
  --trace-out /tmp/trace.json \
  "Compare Raft vs Paxos for a 3-node metadata store"

# Inspect the recorded state-transition and handoff timeline
cargo run --bin mdp -- trace /tmp/trace.json

# Replay deterministically without making network calls
cargo run --bin mdp -- \
  --config examples/research-team.toml \
  --replay-llm /tmp/episode.jsonl \
  run "Compare Raft vs Paxos for a 3-node metadata store"
```

### Compare Orchestration Baselines (`mdp eval`)

Run the same prompt across `independent`, `sequential_debate`, `manager_worker`, and `live_handoff` to compare wall time, token usage, cached tokens, hot resumes, cold restarts, expirations, and peak live contexts:

```bash
cargo run --bin mdp -- --config examples/research-team.toml eval "Design a rate limiter for a multi-region API"
```

### Expose as a Stdio MCP Server (`mdp-mcp`)

External MCP clients (Claude Desktop, Cursor, etc.) can invoke `run_episode` over newline-delimited JSON-RPC 2.0 stdio:

```bash
cargo run --bin mdp-mcp -- --config examples/research-team.toml serve
```

---

## The `handoff` MCP Tool

Every participating agent receives `handoff` on its isolated in-process MCP server (caller identity and episode metadata are host-injected, never model-supplied):

```json
{
  "target": "critic",
  "message": "Check whether the quorum assumption holds under network partitions.",
  "wait": "reply"
}
```

- `target`: single `AgentId` or array of `AgentId`s for fan-out.
- `wait`: `"reply"` (default), `"all"`, `"any"`, or `"none"`.
- Returns `{ status, replies, expired, unavailable }`, where each reply includes `continuity: "hot" | "prefix_cache" | "cold_restart"`.

---

## Configuration

See [examples/research-team.toml](examples/research-team.toml) for a full example defining `[episode]` bounds (`initial_heads`, `max_live_contexts`, `default_agent_ttl_ms`, `episode_deadline_ms`, `synthesis_reserve_ms`, `expiry_policy`) and capability-asymmetric `[[agents]]` entries (including per-agent `allowed_tools` and external `mcp_servers`).

Config precedence: CLI flags → environment variables → project `.mdp.toml` (or `--config`) → `~/.config/mdp/config.toml`.

---

## License

Dual-licensed under `MIT OR Apache-2.0`.
