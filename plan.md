# Implementation Plan: Model Debate Protocol (`mdp`)

An implementation plan for **Live Inference Handoff** ([idea.md](file:///home/andrew/code/model-debate-protocol/idea.md)) built on a Rust workspace maximally compatible with the LLM, MCP, cassette, and configuration architecture in [arch.md](file:///home/andrew/code/model-debate-protocol/arch.md) and [Cargo.toml](file:///home/andrew/code/model-debate-protocol/Cargo.toml).

---

## 1. Goal & Scope

Build a bounded, concurrent multi-agent reasoning runtime whose core primitive is an MCP `handoff` tool that wakes and resumes named, temporarily hot agent continuations rather than spawning fresh invocations.

- **Mental model**: *Deterministic breadth at the start, opportunistic specialization in the middle, hard temporal collapse at the end.*
- **In scope (v1)**:
  - Deterministic multi-head fan-out at episode start.
  - Cooperative yield/resume at tool-call boundaries (`RUNNING` ↔ `WAITING` → `DONE | EXPIRED`).
  - Capability-asymmetric agents with isolated per-agent MCP toolsets.
  - Hard runtime resource bounds (`max_live_contexts`, per-continuation `ttl`, outer `episode_deadline`, reserved synthesis window).
  - Multi-provider LLM adapter (`Anthropic`, `Gemini`, `OpenAI`, `OpenRouter`, `Ollama`), JSONL cassette record/replay, and TOML/env config matching [arch.md](file:///home/andrew/code/model-debate-protocol/arch.md).
  - CLI (`mdp`), stdio MCP server (`mdp-mcp`), structured episode tracing, and a 4-baseline evaluation harness (`mdp eval`).
- **Out of scope (v1)**:
  - Durable long-lived agent persistence across user turns or process restarts.
  - Mid-token decoding interruption (wakeups occur at tool-call boundaries).
  - Custom GPU/KV-cache serving engine (v1 approximates "hot" via retained in-memory context + provider prefix-caching / `keep_alive`, behind a trait that supports future KV-pinning backends).

---

## 2. Workspace & Crate Architecture

Replace the git-specific crates in [Cargo.toml](file:///home/andrew/code/model-debate-protocol/Cargo.toml) with 4 domain-aligned crates while keeping the exact Rust toolchain (`edition = "2021"`, `rust-version = "1.80"`, `MIT OR Apache-2.0`) and workspace dependency versions:

```text
model-debate-protocol/
├── Cargo.toml
├── crates/
│   ├── mdp-core/      # Pure deterministic protocol, state machine, schemas, & trace types
│   ├── mdp-llm/       # Multi-provider LLM client, ModelSpec, Recording/Replay/Mock cassettes
│   ├── mdp-runtime/   # EpisodeCoordinator, ContinuationActor, TTL/deadline, in-process & stdio MCP hub
│   └── mdp-cli/       # Binaries (mdp, mdp-mcp), TOML config, CLI commands, eval harness
└── examples/          # Sample episode configs (architect/critic/researcher/verifier)
```

### Crate Responsibilities & Compatibility Guarantees

1. **`mdp-core`** (zero network, zero wall-clock I/O, zero git deps)
   - Protocol & domain types: `EpisodeId`, `AgentId`, `ContinuationId`, `AgentRole`, `AgentSpec`, `EpisodeConfig`, `EpisodePolicy`.
   - Lifecycle state machine: `ContinuationState` (`Unstarted`, `Running`, `Waiting`, `Done`, `Expired`) and deterministic transition functions + invariant assertions.
   - Handoff DTOs: `HandoffInput` (`target: Single | Many`, `message`, `wait: Reply | All | Any | None`), `HandoffOutput` (`status`, `replies`, `expired`, `unavailable`), `ContinuityKind` (`Hot`, `PrefixCache`, `ColdRestart`).
   - Structured trace events (`EpisodeEvent`) and evaluation metric accumulators.

2. **`mdp-llm`** (direct port/generalization of `commit-untangle-llm`)
   - Keep `SemanticModel` (`generate_json`, `generate_typed` with 1-shot schema repair), `ChatModel` (`chat`, `chat_with_tools`), `ProviderModel`, `ModelSpec`, `RecordingModel`, `ReplayModel`, and `MockModel`.
   - Generalize `SemanticTask` to preserve `InteractiveChat` and `ToolChat` (100% cassette compatibility) plus `Custom(String)` for episode tasks (e.g., synthesis, evaluation judge).
   - Preserve exact JSONL `CassetteEntry` + SHA-256 `cache_key()` format, `ModelSpec::parse` (`provider::model` and bare prefix inference), retry/backoff, `omit_temperature` fallback, and `extract_json_value`.
   - Add optional cache-hint metadata on `ToolChatRequest` (e.g., `cache_prefix_hint: bool`, `keep_alive_secs: Option<u64>`) so providers that support prompt caching or session keep-alive can reduce resume latency/cost without changing the trait surface.

3. **`mdp-runtime`** (Live Inference Handoff coordinator + MCP hub)
   - `EpisodeCoordinator`: owns episode deadline, `max_live_contexts` permit pool, `AgentRegistry`, wait-graph cycle detector, and trace sink.
   - `ContinuationActor`: one `tokio` task per live `AgentId` managing its retained conversation history, per-continuation TTL timer, inbox, and `ToolChatRequest` loop.
   - In-process JSON-RPC 2.0 MCP server/client over `tokio::io::duplex` (mirroring `McpLogClient::connect_toolset` / `serve_mcp_stream_for` from [arch.md](file:///home/andrew/code/model-debate-protocol/arch.md)).
   - External stdio MCP client connector so specialist agents can mount real external MCP servers independently.

4. **`mdp-cli`** (CLI, config, stdio MCP server, eval runner)
   - Binaries:
     - `mdp`: `run`, `eval`, `trace`, `config`.
     - `mdp-mcp`: `serve` (exposes episode/handoff tools over stdio JSON-RPC 2.0).
   - Config manager replacing `git config` with `~/.config/mdp/config.toml` + project-local `.mdp.toml`, keeping the exact key hierarchy (`provider.<id>.apiKey`, `provider.<id>.baseUrl`, `model`, `chatMaxBytes`) and credential precedence: CLI/session overrides → env vars (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_HOST`, `*_BASE_URL`) → project TOML → global TOML.

---

## 3. Core Protocol & Runtime Design

### 3.1 Continuation Lifecycle & Invariants

Each `AgentId` within an episode has at most one live continuation entry in `EpisodeCoordinator`:

```text
Unstarted ──(spawn)──► Running ◄──(peer wakeup / tool result)──► Waiting
                          │                                         │
                          ├──(final answer)──► Done                 ├──(TTL elapsed)──► Expired
                          └──(deadline / cancel)──► Expired         └──(deadline / cancel)──► Expired
```

Enforcing the 5 required invariants from [idea.md](file:///home/andrew/code/model-debate-protocol/idea.md#L155-L161):

| Invariant | Enforcement Mechanism |
| :--- | :--- |
| At most one actively generating invocation per continuation | `EpisodeCoordinator` maps `AgentId -> ContinuationSlot` under a lock; a single `ContinuationActor` task owns the model loop for that agent. |
| Addressing a `WAITING` continuation resumes it, never duplicates | `dispatch_handoff` looks up `AgentId`; if `Waiting`, sends `Wake(HandoffEnvelope)` on the actor's channel and transitions `Waiting -> Running`. |
| Bounded live continuations and outer duration | `tokio::sync::Semaphore` sized to `max_live_contexts` + per-actor `Instant` TTL deadline + outer `tokio::time::timeout_at(episode_deadline)`. |
| Observable terminal result for every handoff | Every handoff returns a typed `HandoffOutput` with `status: Replied | Partial | Expired | Unavailable | Cancelled | TimedOut`. |
| Capability isolation | Each actor connects to its own `tokio::io::duplex` MCP server instance initialized strictly with `AgentSpec.allowed_tools` + `handoff`. |

### 3.2 Handling Reentrant Cycles (`A → B → C → A`)

In [idea.md §3.2](file:///home/andrew/code/model-debate-protocol/idea.md#L51-L58), `A` yields on `handoff(B, x)`, `B` yields on `handoff(C, y)`, and `C` calls `handoff(A, z)`. A naive blocking RPC would deadlock because `A` is blocked waiting on `B`.

**Design**:
- Each `ContinuationActor` maintains:
  1. `inbox`: incoming `HandoffEnvelope { call_id, from, message, reply_tx }` from peers.
  2. `pending_waits`: active outbound handoff joins awaiting replies.
- When `A` calls `handoff(B, x, wait="reply")`, `A` enters `Waiting` and `tokio::select!`s over:
  - its `pending_waits` completing,
  - a new peer message arriving in `inbox`,
  - its per-continuation TTL timer,
  - episode cancellation/deadline.
- When `C` calls `handoff(A, z)`, `A` wakes from `Waiting -> Running` with an injected peer-message turn (`[Handoff from C (call_id=...)] z`) while keeping its `pending_waits` for `B` registered. `A` responds to `C` (resolving `C`'s wait), and if `B`'s reply arrived in the meantime it is delivered immediately; otherwise `A` re-enters `Waiting` for `B`.
- **Deadlock guard**: `EpisodeCoordinator` tracks a lightweight `wait_edges` map (`caller -> targets`) and `max_handoff_depth` / `max_handoffs_per_episode`. If a direct mutual block occurs with no runnable actors, or depth/budget is exceeded, the coordinator returns `status: "unavailable"` with reason `cycle_or_budget_exceeded` rather than stalling until the outer deadline.

### 3.3 MCP `handoff` Tool Schema

Exposed on every agent's in-process MCP server. Host metadata (`episode_id`, `caller_agent`, `continuation_id`) is bound into the per-agent MCP server closure—never passed as model arguments.

```json
{
  "name": "handoff",
  "description": "Send a message to one or more peer agents. If a target has a live suspended context, resumes it in place.",
  "inputSchema": {
    "type": "object",
    "required": ["target", "message"],
    "properties": {
      "target": {
        "oneOf": [
          { "type": "string" },
          { "type": "array", "items": { "type": "string" }, "minItems": 1 }
        ]
      },
      "message": { "type": "string" },
      "wait": {
        "type": "string",
        "enum": ["reply", "all", "any", "none"],
        "default": "reply"
      }
    }
  }
}
```

Output payload returned as MCP tool result JSON:

```json
{
  "status": "replied | partial | expired | unavailable | cancelled | timed_out",
  "replies": [
    {
      "agent": "critic",
      "content": "...",
      "continuity": "hot | prefix_cache | cold_restart"
    }
  ],
  "expired": ["researcher"],
  "unavailable": []
}
```

Optional companion read-only tool: `list_peers` returning each configured peer's `agent_id`, `role`, `state` (`unstarted | running | waiting | done | expired`), and `capabilities` (tool names) so agents can route by capability rather than hard-coded names ([idea.md §10.3](file:///home/andrew/code/model-debate-protocol/idea.md#L168)).

### 3.4 Episode Execution Phases

1. **Phase 1 — Deterministic Fan-Out**:
   - Launch configured `initial_heads` (default: `primary`, `critic`, `alternative`) concurrently on the user prompt.
   - Optional `initial_independent_turn: bool` (default `true`): suppresses `handoff` tool availability on turn 0 of each initial head so every head commits to an independent initial trajectory before cross-talk begins ([idea.md §9](file:///home/andrew/code/model-debate-protocol/idea.md#L138)).
2. **Phase 2 — Opportunistic Specialization & Handoffs**:
   - Heads may invoke their local MCP tools or `handoff` to wake peer heads or lazily spawn specialist agents (`researcher`, `executor`, `verifier`) up to `max_live_contexts`.
   - `wait="all"` waits until every target replies or expires/fails; `wait="any"` resolves on the first reply while remaining targets continue; `wait="none"` enqueues and returns immediately without yielding.
   - **Expiry policy** (configurable per episode): `ReturnExpired` (default — caller receives `status: "expired"` and decides next step) or `AutoColdRestart` (spawns a fresh continuation and tags reply `continuity: "cold_restart"`).
3. **Phase 3 — Hard Temporal Collapse (Synthesis)**:
   - Triggered when all `initial_heads` reach `Done` **or** at `episode_deadline - synthesis_reserve`.
   - Coordinator cancels remaining in-flight tasks, collects final outputs (and latest partial reasoning from timed-out/expired heads) plus a compact handoff summary, and invokes the `synthesizer` head (using its reserved TTL budget) to produce the final answer.

---

## 4. Phased Implementation Roadmap

### Phase 0: Workspace Scaffold & `mdp-llm` Port
- Update [Cargo.toml](file:///home/andrew/code/model-debate-protocol/Cargo.toml) workspace members to `crates/mdp-core`, `crates/mdp-llm`, `crates/mdp-runtime`, `crates/mdp-cli` (remove unused git-only deps like `sha1`, `memchr`, `libc`).
- Implement `mdp-llm` following [arch.md §1.3 & §2.A](file:///home/andrew/code/model-debate-protocol/arch.md#L10-L39):
  - `lib.rs`: `SemanticModel`, `ChatModel`, `SemanticTask` (`InteractiveChat`, `ToolChat`, `Custom(String)`), `StructuredRequest`, `ChatRequest`, `ToolChatRequest`, `ToolChatResponse`, `RecordingModel`, `ReplayModel`, `MockModel`, `CassetteEntry`.
  - `provider.rs`: `ModelSpec::parse`, `ProviderModel` (`Anthropic`, `Gemini`, `OpenAi`, `OpenRouter`, `Ollama`), retry/backoff, `omit_temperature`, `extract_json_value`.
- **Deliverable**: `cargo test -p mdp-llm` passes (model spec parsing, cassette round-trip, mock/replay determinism, provider request serialization).

### Phase 1: Core Protocol & State Machine (`mdp-core`)
- Implement `types.rs` (IDs, `AgentSpec`, `EpisodeConfig`, `ExpiryPolicy`, `WaitPolicy`, `HandoffInput`, `HandoffOutput`, `ContinuityKind`).
- Implement `state.rs` (`ContinuationState` transitions, invariant checks, wait-graph cycle detection).
- Implement `trace.rs` (`EpisodeEvent`, `EpisodeTrace`, `EpisodeMetrics` — wall time, tokens, hot-resume hits, expirations, peak live contexts).
- Implement `schema.rs` (JSON schemas for `handoff` and `list_peers` tools).
- **Deliverable**: `cargo test -p mdp-core` passes with thorough unit tests for every state transition, invariant violation, and cycle detection case.

### Phase 2: In-Process MCP Hub & Live Continuation Runtime (`mdp-runtime`)
- Implement `mcp.rs`:
  - Minimal JSON-RPC 2.0 MCP server (`initialize`, `tools/list`, `tools/call`) running over `tokio::io::duplex` (in-process) and `AsyncRead + AsyncWrite` (reusable for stdio in `mdp-mcp`).
  - `McpClient` supporting both in-process duplex streams and external child-process stdio MCP servers.
  - Built-in local tool registry (e.g., `handoff`, `list_peers`, plus simple opt-in demo tools like read-only `calc`/`kv_note` for testing capability asymmetry).
- Implement `actor.rs`: `ContinuationActor` loop driving `ChatModel::chat_with_tools`, retaining conversation history, enforcing `max_tool_rounds` + history trimming, handling `Waiting` wakeup on peer messages, and enforcing per-agent TTL.
- Implement `coordinator.rs`: `EpisodeCoordinator` managing deterministic fan-out, lazy specialist spawning, `max_live_contexts` permits, `handoff` routing (`reply`/`all`/`any`/`none`), expiry policy, outer deadline, and Phase 3 synthesis collapse.
- **Deliverable**: Deterministic async test suite in `mdp-runtime` using `MockModel` + `tokio::time::pause()` covering:
  1. Deterministic multi-head fan-out with independent first turn.
  2. `A -> B -> C -> A` resume without duplicating `A` (verifying `continuity == Hot` and retained context).
  3. Fan-out `all`, `any`, and `none` join semantics.
  4. Per-continuation TTL expiration (`ReturnExpired` vs `AutoColdRestart`).
  5. `max_live_contexts` cap and `episode_deadline` temporal collapse into synthesis.
  6. Strict capability isolation (agent without tool X cannot list or call tool X).
  7. Cycle/budget deadlock prevention.

### Phase 3: CLI, Config, & `mdp-mcp` Server (`mdp-cli`)
- Implement `config.rs`: TOML loader (`~/.config/mdp/config.toml` + `.mdp.toml`) with env var precedence matching [arch.md §2.C](file:///home/andrew/code/model-debate-protocol/arch.md#L46-L49), plus preset agent teams (e.g., `default` = `primary` + `critic` + `alternative` + `synthesizer`; `research` adding `researcher` + `verifier`).
- Implement `mdp` binary (`clap`):
  - `mdp run "<prompt>"` with `--config`, `--model`, `--episode-ttl-ms`, `--agent-ttl-ms`, `--max-live`, `--record-llm <path>`, `--replay-llm <path>`, `--trace-out <path>`, `--json`.
  - `mdp trace <file>` to render a readable timeline of agent states, handoffs, and metrics.
  - `mdp config show` (redacted keys, active model/provider resolution).
- Implement `mdp-mcp` binary:
  - `mdp-mcp serve` exposing `run_episode` over stdio MCP so external clients (Claude, Cursor, etc.) can invoke bounded multi-head reasoning episodes directly.
- **Deliverable**: End-to-end CLI runs verified via recorded JSONL cassettes in CI and live provider smoke tests locally.

### Phase 4: Evaluation Harness & Provider Cache Hints
- Implement `mdp eval` comparing 4 orchestration strategies on the same prompt suite (with `--record-llm`/`--replay-llm` support):
  1. `independent` — parallel heads, no handoffs, then synthesis.
  2. `sequential_debate` — single sequential floor (AutoGen-style).
  3. `manager_worker` — manager invoking specialists as cold agent-as-tool calls.
  4. `live_handoff` — deterministic multi-heading + resumable live handoffs.
- Output JSON/Markdown comparison table: wall-clock latency, input/output/cached tokens, hot-resume hit rate, expiration count, peak live contexts, and optional rubric/judge score.
- Wire provider-specific cache hints in `mdp-llm` (Anthropic `cache_control` breakpoints, Ollama `keep_alive`, OpenAI/Gemini prefix reuse metrics) to measure real hot-resume savings.

### Phase 5 (Optional / Follow-Up): Web Timeline UI (`mdp-scope`)
- Reuse the `/api/config*` and `/api/chat/*` REST + SSE contract from [arch.md §2.D](file:///home/andrew/code/model-debate-protocol/arch.md#L51-L54).
- Stream `EpisodeEvent` over SSE to visualize concurrent agent swimlanes (`Running`, `Waiting`, `Expired`, `Done`), handoff arcs, and TTL countdowns.

---

## 5. Verification Strategy

- **Unit tests (`mdp-core`, `mdp-llm`)**: Pure deterministic tests for state transitions, JSON schema extraction, `ModelSpec` parsing, and SHA-256 cassette keys.
- **Simulated-clock runtime tests (`mdp-runtime`)**: Use `tokio::time::pause()` and scripted `MockModel` responses so TTL expiration, `any`/`all` joins, reentrant `A->B->C->A` wakes, and deadline synthesis are 100% deterministic and fast.
- **Cassette replay tests (`mdp-cli`)**: Commit small JSONL cassettes for regression-testing full CLI episodes and `mdp-mcp serve` stdio framing without network calls.
- **Live provider smoke tests**: Opt-in tests gated on `MDP_LIVE_TESTS=1` and provider API keys.

---

## 6. Key Design Defaults (Open to Adjustment)

1. **Wakeup granularity**: Tool-call boundaries only in v1 (no mid-stream decoding interruption).
2. **Default expiry policy**: `ReturnExpired` so the calling model explicitly observes expiration and decides whether to proceed or request a cold restart (configurable to `AutoColdRestart`).
3. **Initial independence**: `initial_independent_turn = true` by default so initial heads produce divergent reasoning before cross-examination begins.
4. **Reentrant wakeups**: Waking a `WAITING` agent (`C -> A` while `A` waits on `B`) delivers `C`'s message immediately while preserving `A`'s pending wait on `B`, guarded by `max_handoffs_per_episode` and wait-graph cycle checks.
