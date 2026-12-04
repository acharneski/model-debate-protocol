
### 1. Current Architecture Overview

The workspace ([Cargo.toml](file:///home/andrew/code/Tools/tools/git-untangle/Cargo.toml)) is organized into 4 Rust crates plus an embedded React/TypeScript web UI ([gitscope/](file:///home/andrew/code/Tools/tools/git-untangle/gitscope)):

1. **`commit-untangle-core`** ([crates/commit-untangle-core](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-core))
   - Pure deterministic domain logic (graphs, clustering, diffs/hunks, replay, verification, MCS, review models). No HTTP or Git CLI calls.
2. **`commit-untangle-git`** ([crates/commit-untangle-git](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-git))
   - Git execution substrate (`GitCliBackend`, worktrees, notes, tempdirs, `mcs_runner`).
3. **`commit-untangle-llm`** ([crates/commit-untangle-llm](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-llm))
   - **Traits & Request/Response DTOs** ([lib.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-llm/src/lib.rs)):
     - `SemanticModel` (`generate_json(StructuredRequest) -> Value`) + `generate_typed<T>()` (1-shot schema-validation repair retry).
     - `ChatModel` (`chat(ChatRequest) -> String` and `chat_with_tools(ToolChatRequest) -> ToolChatResponse`).
     - Decorators & test doubles: `RecordingModel<M>`, `ReplayModel` (JSONL cassette keyed by SHA-256 `cache_key()`), and `MockModel`.
   - **Multi-Provider HTTP Adapter** ([provider.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-llm/src/provider.rs)):
     - `ModelSpec::parse` (`provider::model` or prefix inference for `claude*`, `gemini*`, `gpt*`/`o1*`/`o3*`/`o4*`).
     - `ProviderModel` supporting `Anthropic`, `Gemini`, `OpenAi`, `OpenRouter`, and `Ollama` over `reqwest`, with backoff retries, automatic `temperature` omission fallback (`omit_temperature`), and `extract_json_value` (fence stripping + outermost `{...}` extraction).
   - **Domain Prompts & Schemas** ([prompts.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-llm/src/prompts.rs), [schemas.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-llm/src/schemas.rs)):
     - The *only* place `commit-untangle-llm` touches `commit-untangle-core` is `prompts.rs` (and `provider_conformance.rs` tests). `lib.rs` and `provider.rs` are already domain-agnostic except for the `SemanticTask` enum variants.
4. **`commit-untangle-cli`** ([crates/commit-untangle-cli](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli))
   - **Binaries**: `git-untangle`, `git-chat`, `git-mcs`, `git-review`, `git-scope`, `git-mcp`.
   - **In-process + Stdio MCP**: [mcp_log.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/mcp_log.rs) and [mcp_serve.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/mcp_serve.rs) implement a JSON-RPC 2.0 MCP server (`serve_mcp_stream_for`). `McpLogClient::connect_toolset` connects in-process over `tokio::io::duplex` streams, while `git-mcp serve` exposes the exact same toolsets over stdio for external clients.
   - **CLI Chat Loop** ([chat.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/chat.rs)): REPL / one-shot `--prompt` loop driving `ChatModel::chat_with_tools` against `McpLogClient` (up to `MAX_MCP_TOOL_ROUNDS`), with `--record-llm` / `--replay-llm` cassette support.
   - **Local Web Server + Embedded SPA** ([scope.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/scope.rs), [scope_chat.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/scope_chat.rs), [scope_config.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/scope_config.rs)):
     - Serves the Vite-built `gitscope` bundle (embedded via `build.rs` or `--assets-dir`).
     - Exposes `/api/config*`, `/api/chat/config`, `/api/chat/sessions*` (with SSE streaming via `write_chat_sse_stream` and `ChatStreamEvent`), and `/api/rpc`.
     - `ScopeConfigManager::build_provider_model` resolves credentials in precedence: session-only UI overrides → process env vars (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_HOST`, plus `*_BASE_URL`) → local/global config.

---

### 2. How to Build a Maximally Compatible Non-Git LLM App

To keep maximum compatibility with this architecture (providers, cassettes, MCP protocol, config/env conventions, and optional web chat UI):

#### A. Extract / Reuse the LLM Core Directly
- **Keep `ProviderModel`, `ModelSpec`, `ChatModel`, `SemanticModel`, `RecordingModel`, `ReplayModel`, and `MockModel` unchanged** in their own crate (or depend on `commit-untangle-llm` if you split `prompts.rs` out of it).
- **Generalize `SemanticTask`** ([lib.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-llm/src/lib.rs#L86-L97)): Keep `InteractiveChat` and `ToolChat` (so chat cassettes remain 100% compatible), and either make `SemanticTask` a string/newtype or add a `Custom(String)` variant for your non-git structured tasks.
- **Preserve the JSONL cassette format** (`CassetteEntry` + SHA-256 `cache_key()`): `--record-llm` and `--replay-llm` will work identically across both apps.

#### B. Mirror the Tooling & MCP Pattern
- **Use the same `McpLogClient` + `tokio::io::duplex` + stdio MCP server pattern** ([mcp_log.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/mcp_log.rs#L1403-L1458)):
  - Define your app's `ToolDefinition` schemas and dispatch them inside an in-process JSON-RPC 2.0 MCP server.
  - Expose the same toolset via a `<app>-mcp serve` subcommand/binary so external agents (Claude, Cursor, etc.) and your own chat loop share one tool implementation.
- **Reuse the `ToolChatRequest` / `ToolChatResponse` loop** from [chat.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/chat.rs) / [scope_chat.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/scope_chat.rs) (including `trim_tool_history` and max-round guards).

#### C. Keep Env, Model Spec, and Config Conventions Compatible
- **Model spec syntax**: `provider::model` (e.g., `anthropic::claude-sonnet-4-5`, `gemini::gemini-2.5-pro`, `openai::gpt-4.1`, `openrouter::...`, `ollama::...`) and bare prefix inference.
- **Environment variables**: Reuse the exact env vars in `ProviderModel::from_env` (`ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GEMINI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OLLAMA_HOST`).
- **Config backend**: Replace `git config` in `ScopeConfigManager` ([scope_config.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/scope_config.rs)) with a TOML/JSON config file (e.g., `~/.config/<app>/config.toml` + project-local `.<app>.toml`), while keeping the same key structure (`provider.<id>.apiKey`, `provider.<id>.baseUrl`, `model`, `chatMaxBytes`) and `ProviderConfigStatusDto` / `ConfigSnapshotDto` JSON shapes.

#### D. Reuse the Web Chat & Config API Contract (If Building a UI)
- Keep the `/api/config*` and `/api/chat/*` REST + SSE endpoints and camelCase DTOs from [scope_chat.rs](file:///home/andrew/code/Tools/tools/git-untangle/crates/commit-untangle-cli/src/scope_chat.rs) and [chatApi.ts](file:///home/andrew/code/Tools/tools/git-untangle/gitscope/src/chatApi.ts):
  - `GET /api/chat/config`, `POST /api/chat/sessions`, `GET /api/chat/sessions/:id/stream` (SSE `ChatStreamEvent`).
  - Swap `ChatMode` variants (`General`, `Log`, `Diff`, `Mergetool`, `Commit`, `Review`, `Command`) for your domain's modes, keeping `General` and `Command` (or equivalent) as the baseline.
