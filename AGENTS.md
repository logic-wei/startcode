# startcode — Agent Instructions

A Rust CLI that launches code agent CLIs (`codex`, `claude`) by starting a local HTTP proxy that converts each client's native API protocol to the OpenAI Chat Completion API, then forwarding to a user-configured backend.

## Build & Run

```bash
cargo build                        # dev build
cargo build --release              # release build
cargo run -- claude                # run directly
./target/debug/startcode --help
```

No tests exist yet. Lint: `cargo clippy`.

## Architecture

```
startcode <client> [args]
  → logger::init()                 # opens ~/.config/startcode/proxy.log
  → config::load() or tui::run()  # first-run TUI if no config
  → proxy::start(config)          # axum server on 127.0.0.1:0 (random port)
  → launcher::launch(client, port, model, args)  # injects env vars, spawns subprocess
```

### Key files

| File | Role |
|------|------|
| `src/main.rs` | CLI entry, clap subcommands (`codex`, `claude`, `config`) |
| `src/config.rs` | `~/.config/startcode/config.toml` — `base_url`, `api_key`, `model` |
| `src/logger.rs` | File logger → `~/.config/startcode/proxy.log`; use `plog!()` macro |
| `src/tui.rs` | ratatui first-run config form |
| `src/launcher.rs` | Spawns client subprocess with protocol-specific env vars |
| `src/proxy/mod.rs` | axum router; `POST /v1/responses` (codex), `POST /v1/messages` (claude), `ANY /` (health) |
| `src/proxy/convert.rs` | Shared Chat Completion types + `parse_chat_stream()` SSE parser |
| `src/proxy/codex.rs` | Responses API ↔ Chat Completion conversion (non-streaming + SSE) |
| `src/proxy/claude.rs` | Anthropic Messages API ↔ Chat Completion conversion (non-streaming + SSE) |

## Conventions

- **Logging**: Never use `eprintln!` inside proxy handlers. Use `crate::plog!("...")` — it writes to the log file without polluting the client's terminal UI.
- **`eprintln!`** is reserved for `main.rs` user-facing messages only (proxy port, log path).
- Config is loaded once in `run_client()` and cloned before passing to `proxy::start()` (which moves it).
- `model` from config always overrides whatever model name the client sends — set in `to_chat_request()` in both `codex.rs` and `claude.rs`.
- Backend errors are logged via `plog!` and returned as-is to the client (status + body passthrough).

## Environment variables injected per client

| Client | Variables set |
|--------|--------------|
| `codex` | `OPENAI_BASE_URL`, `OPENAI_API_KEY` |
| `claude` | `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` |

## Known backend quirks (already handled)

- Some backends omit `model` in streaming chunks → `ChatChunk.model` has `#[serde(default)]`
- Some backends send `"finish_reason": ""` instead of `null` → custom deserializer in `convert.rs` maps `""` → `None`
- Some backends omit the trailing `\n\n` on the last SSE chunk → `parse_chat_stream()` flushes the buffer after the byte stream closes
- Some backends include `reasoning_content` in delta → accepted and silently ignored

## Adding a new client

1. Add a new `Command` variant in `main.rs`
2. Add env var injection in `launcher::launch()` in `launcher.rs`
3. Add a new handler file `src/proxy/<client>.rs` with request/response conversion
4. Register routes in `proxy/mod.rs`
