# startcode

**[中文](README.zh.md)**

A lightweight CLI launcher for AI code agents (`codex`, `claude`) that bridges the gap between each agent's native API protocol and your own Chat Completion-compatible backend.

### The Problem

- **OpenAI Codex CLI** only speaks the [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses)
- **Anthropic Claude CLI** only speaks the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages)
- You have a Chat Completion-compatible backend (OpenAI, local Ollama, DeepSeek, any OpenAI-compatible API…)

`startcode` sits in the middle: it starts a local proxy that translates each client's native protocol into Chat Completion requests, forwards them to your backend, and translates the responses back — transparently, with full streaming support.

```
codex / claude
    │  (native protocol)
    ▼
startcode proxy  ──→  your Chat Completion backend
    │  (converted response)
    ▼
codex / claude
```

### Features

- **Protocol conversion** — Responses API ↔ Chat Completion, Anthropic Messages API ↔ Chat Completion
- **Streaming** — full SSE streaming with correct event sequences for each client
- **Tool/function calling** — tool calls converted in both directions
- **Model override** — pin all requests to the model name your backend expects, regardless of what the client sends
- **First-run TUI** — interactive terminal UI to configure your backend on first launch
- **Optional logging** — pass `--log` / `-l` to write proxy activity to `~/.config/startcode/logs/proxy-<pid>.log`; each instance gets its own file, logging is off by default

### Prerequisites

- Rust toolchain (`cargo`) — [install](https://rustup.rs)
- `codex` CLI — `npm install -g @openai/codex`
- `claude` CLI — `npm install -g @anthropic-ai/claude-code`
- A Chat Completion-compatible API backend

### Installation

```bash
git clone <this-repo>
cd startcode
cargo build --release
# Add to PATH
cp target/release/startcode ~/.local/bin/
```

### Usage

```bash
# First run — opens a TUI to configure your backend
startcode claude
startcode codex

# Enable proxy logging (written to ~/.config/startcode/logs/proxy-<pid>.log)
startcode --log claude
startcode --log codex

# Open the configuration UI at any time
startcode config

# Pass extra arguments to the underlying client
startcode claude -- --verbose
startcode codex -- --full-auto
```

On first run (or when no configuration is found), a terminal UI opens:

```
┌─────────────────── startcode — Configure Backend ──────────────────────┐
│                                                                         │
│  ┌─ Backend Base URL ──────────────────────────────────────────────┐   │
│  │ https://api.openai.com/v1_                                       │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│  ┌─ API Key ──────────────────────────────────────────────────────┐    │
│  │ sk-...xxxx_                                                      │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│  ┌─ Model ────────────────────────────────────────────────────────┐    │
│  │ gpt-4o_                                                          │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│       Tab/↑↓  Navigate    Enter  Save & Continue    Esc  Quit          │
└─────────────────────────────────────────────────────────────────────────┘
```

Configuration is saved to `~/.config/startcode/config.toml`.

### Configuration

```toml
# ~/.config/startcode/config.toml
[backend]
base_url = "https://api.openai.com/v1"   # Any OpenAI-compatible endpoint
api_key  = "sk-..."
model    = "gpt-4o"                      # Overrides whatever model the client requests
```

**`model`** is the key field: it replaces whatever model name the client sends with the model your backend actually supports. For example, set `model = "deepseek-chat"` when using the DeepSeek API, or `model = "llama3.2"` for a local Ollama instance.

### Debugging

Logging is disabled by default. Enable it with `--log` / `-l`:

```bash
startcode --log claude
# Prints: [startcode] Log: /home/<user>/.config/startcode/logs/proxy-<pid>.log

# Follow the log live
tail -f ~/.config/startcode/logs/proxy-<pid>.log
```

Each `startcode` instance writes to its own file (keyed by PID), so running multiple instances in parallel never mixes their logs.

### Supported Backends

Any OpenAI Chat Completion-compatible API, including:

| Backend | `base_url` |
|---------|-----------|
| OpenAI | `https://api.openai.com/v1` |
| DeepSeek | `https://api.deepseek.com/v1` |
| Ollama | `http://localhost:11434/v1` |
| LM Studio | `http://localhost:1234/v1` |
| Azure OpenAI | `https://<resource>.openai.azure.com/openai/deployments/<deployment>` |
| Any OpenAI-compatible proxy | custom URL |

### Compatibility Notes

- **`claude context` command** — The `context` command in the Claude CLI displays context-window token usage. It calls `/v1/messages/count_tokens` many times in parallel. `startcode` handles this locally rather than forwarding to the backend, avoiding rate limiting on the real API. The count is a CJK-friendly approximation: ASCII chars ÷ 4 + non-ASCII chars × 1.
