# startcode — Agent Instructions

A Rust CLI that launches code agent CLIs (`codex`, `claude`) by starting a local HTTP proxy that converts each client's native API protocol to the OpenAI Chat Completion API, then forwarding to a user-configured backend.

## Build & Run

```bash
cargo build                        # dev build
cargo build --release              # release build
cargo run -- claude                # run directly
./target/debug/startcode --help
```

Run tests with `cargo test` (unit tests live in `#[cfg(test)] mod tests` inside each proxy module). Lint: `cargo clippy`.

## Architecture

```
startcode [--log] <client> [args]
  → logger::init()                 # only when --log; opens ~/.config/startcode/logs/proxy-<pid>.log
  → config::load() or tui::run()  # first-run TUI if no config
  → proxy::start(config)          # axum server on 127.0.0.1:0 (random port)
  → launcher::launch(client, port, model, args)  # injects env vars, spawns subprocess
```

### Key files

| File | Role |
|------|------|
| `src/main.rs` | CLI entry, clap subcommands (`codex`, `claude`, `config`) |
| `src/config.rs` | `~/.config/startcode/config.toml` — `base_url`, `api_key`, `model` |
| `src/logger.rs` | File logger → `~/.config/startcode/logs/proxy-<pid>.log`; only active when `--log` is passed; use `plog!()` macro |
| `src/tui.rs` | ratatui first-run config form |
| `src/launcher.rs` | Spawns client subprocess with protocol-specific env vars |
| `src/proxy/mod.rs` | axum router; `POST /v1/responses` and `POST /responses` (codex), `POST /v1/messages` and `POST /v1/messages/count_tokens` (claude), `ANY /` (health) |
| `src/proxy/convert.rs` | Shared Chat Completion types + `parse_chat_stream()` SSE parser |
| `src/proxy/codex.rs` | Responses API ↔ Chat Completion conversion (non-streaming + SSE) |
| `src/proxy/claude.rs` | Anthropic Messages API ↔ Chat Completion conversion (non-streaming + SSE) |

## Conventions

- **Logging**: Never use `eprintln!` inside proxy handlers. Use `crate::plog!("...")` — it writes to the log file without polluting the client's terminal UI. Note: logging is disabled by default; `plog!` is a no-op unless `--log` / `-l` was passed at startup.
- **`eprintln!`** is reserved for `main.rs` user-facing messages only (proxy port, log path).
- Config is loaded once in `run_client()` and cloned before passing to `proxy::start()` (which moves it).
- `model` from config always overrides whatever model name the client sends — set in `to_chat_request()` in both `codex.rs` and `claude.rs`.
- Backend errors are logged via `plog!` and returned as-is to the client (status + body passthrough).

## Client configuration details

### codex

codex ignores `OPENAI_BASE_URL` / `OPENAI_API_KEY` env vars entirely. It uses a custom provider config via `-c` flags:

| `-c` flag | Purpose |
|-----------|--------|
| `model_providers.startcode.name="startcode"` | Provider display name (must not be empty) |
| `model_providers.startcode.base_url="http://127.0.0.1:{port}"` | Proxy URL — note: no `/v1` suffix; codex appends `/responses` to get the endpoint |
| `model_providers.startcode.experimental_bearer_token="startcode-proxy"` | Dummy bearer token (proxy doesn't validate it) |
| `model_provider="startcode"` | **Key flag**: selects our custom provider (without this, codex uses the built-in OpenAI provider) |
| `model="{model}"` | Model name override |

**Important**: `ModelProviderInfo` in codex has no `api_key` field. Use `experimental_bearer_token` for a literal token or `env_key` for an env-var-backed key.

**Route quirk**: codex sends requests to `{base_url}/responses` (not `/v1/responses`), so the proxy registers both `/responses` and `/v1/responses`.

### claude

clauде uses standard environment variables:

| Variable | Value |
|----------|-------|
| `ANTHROPIC_BASE_URL` | `http://127.0.0.1:{port}` |
| `ANTHROPIC_AUTH_TOKEN` | `"startcode-proxy"` (dummy) |
| `ANTHROPIC_MODEL` + all tier variants | configured model name |

## Known backend quirks (already handled)

- `POST /v1/messages/count_tokens` (used by claude's `context` command) is handled locally — token count is estimated with a two-track heuristic: ASCII chars ÷ 4 + non-ASCII chars × 1 (CJK approximates to ~1 token per scalar). Forwarding to the backend is not viable because claude issues many parallel count requests which triggers rate limiting on the real API.
- Some backends omit `model` in streaming chunks → `ChatChunk.model` has `#[serde(default)]`
- Some backends send `"finish_reason": ""` instead of `null` → custom deserializer in `convert.rs` maps `""` → `None`
- Some backends omit the trailing `\n\n` on the last SSE chunk → `parse_chat_stream()` flushes the buffer after the byte stream closes
- Some backends include `reasoning_content` in delta → accepted and silently ignored
- TCP can split a multi-byte UTF-8 character (e.g. Chinese text) across reads → `parse_chat_stream()` buffers raw bytes and only decodes UTF-8 on complete `\n\n`-delimited SSE events, avoiding replacement-character corruption

## Adding a new client

1. Add a new `Command` variant in `main.rs`
2. Add env var injection in `launcher::launch()` in `launcher.rs`
3. Add a new handler file `src/proxy/<client>.rs` with request/response conversion
4. Register routes in `proxy/mod.rs`
