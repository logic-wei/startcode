# startcode

**[English](README.md)**

一个轻量级的 AI 代码 agent 启动器，支持 `codex`、`claude`，通过本地代理将各客户端的原生 API 协议转换为 Chat Completion 协议，并转发给你自己配置的后端。

## 解决的问题

- **OpenAI Codex CLI** 只支持 [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses)
- **Anthropic Claude CLI** 只支持 [Anthropic Messages API](https://docs.anthropic.com/en/api/messages)
- 你有一个兼容 Chat Completion 的后端（OpenAI、本地 Ollama、DeepSeek、任意 OpenAI 兼容接口……）

`startcode` 作为中间层：它启动一个本地代理，将每个客户端的原生协议翻译成 Chat Completion 请求，转发给你的后端，并将响应翻译回去——完全透明，支持完整的流式输出。

```
codex / claude
    │  （原生协议）
    ▼
startcode 代理  ──→  你的 Chat Completion 后端
    │  （转换后的响应）
    ▼
codex / claude
```

## 功能特性

- **协议转换** — Responses API ↔ Chat Completion，Anthropic Messages API ↔ Chat Completion
- **流式输出** — 完整 SSE 流式支持，为每个客户端生成正确的事件序列
- **工具调用** — 双向转换 tool/function calling
- **模型名覆盖** — 将所有请求中的模型名统一替换为后端支持的名称
- **首次运行 TUI** — 首次启动时弹出终端交互界面配置后端
- **可选日志** — 传入 `--log` / `-l` 后，代理活动写入 `~/.config/startcode/logs/proxy-<pid>.log`；每个实例独立文件，默认关闭

## 前置条件

- Rust 工具链（`cargo`）— [安装](https://rustup.rs)
- `codex` CLI — `npm install -g @openai/codex`
- `claude` CLI — `npm install -g @anthropic-ai/claude-code`
- 一个兼容 Chat Completion 的 API 后端

## 安装

```bash
git clone <本仓库>
cd startcode
cargo build --release
# 加入 PATH
cp target/release/startcode ~/.local/bin/
```

## 使用方法

```bash
# 首次运行会弹出 TUI 配置界面
startcode claude
startcode codex

# 启用代理日志（写入 ~/.config/startcode/logs/proxy-<pid>.log）
startcode --log claude
startcode --log codex

# 随时打开配置界面
startcode config

# 将额外参数透传给客户端
startcode claude -- --verbose
startcode codex -- --full-auto
```

首次运行（或没有配置文件时），会显示终端配置界面，填写三个字段后按 **Enter** 保存：

- **Backend Base URL** — Chat Completion 后端地址（如 `https://api.openai.com/v1`）
- **API Key** — 后端 API 密钥
- **Model** — 后端模型名称（会覆盖客户端自带的模型名）

配置保存至 `~/.config/startcode/config.toml`。

## 配置文件

```toml
# ~/.config/startcode/config.toml
[backend]
base_url = "https://api.openai.com/v1"   # 任意 OpenAI 兼容接口
api_key  = "sk-..."
model    = "gpt-4o"                      # 覆盖客户端发送的模型名
```

**`model` 字段**是关键：它会将客户端发送的模型名（如 `claude-opus-4-5`、`o4-mini`）替换为你后端实际支持的名称。例如使用 DeepSeek 时设置 `model = "deepseek-chat"`，使用本地 Ollama 时设置 `model = "llama3.2"`。

## 调试

日志默认关闭，使用 `--log` / `-l` 开启：

```bash
startcode --log claude
# 打印：[startcode] Log: /home/<user>/.config/startcode/logs/proxy-<pid>.log

# 实时跟踪日志
tail -f ~/.config/startcode/logs/proxy-<pid>.log
```

每个 `startcode` 实例都写入独立文件（按 PID 区分），并发启动多个实例时日志不会混淆。

## 支持的后端

任何兼容 OpenAI Chat Completion 的 API，包括：

| 后端 | `base_url` |
|------|-----------|
| OpenAI | `https://api.openai.com/v1` |
| DeepSeek | `https://api.deepseek.com/v1` |
| Ollama（本地） | `http://localhost:11434/v1` |
| LM Studio（本地） | `http://localhost:1234/v1` |
| Azure OpenAI | `https://<resource>.openai.azure.com/openai/deployments/<deployment>` |
| 任意 OpenAI 兼容代理 | 自定义地址 |

## 兼容性说明

- **`claude context` 命令** — Claude CLI 的 `context` 命令用于显示上下文窗口的 token 用量。它会并发调用多次 `/v1/messages/count_tokens`。`startcode` 在本地处理此接口，不转发给后端，从而避免触发 API 限流。计数结果为 CJK 友好的近似值：ASCII 字符 ÷ 4 + 非 ASCII 字符 × 1。
