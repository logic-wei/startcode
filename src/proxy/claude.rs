/// Proxy handler for the Anthropic Messages API (POST /v1/messages).
///
/// Converts Anthropic API ↔ Chat Completion API so that the claude CLI
/// (which only speaks the Anthropic API) can use any Chat Completion backend.
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use uuid::Uuid;

use super::{
    convert::{
        anthropic_tool_choice_to_chat, content_to_string, finish_reason_to_anthropic,
        parse_chat_stream, ChatMessage, ChatRequest, ChatResponse, ChatTool, FunctionDef,
        StreamOptions, ToolCall, FunctionCall,
    },
    AppState,
};

// ─── Anthropic request types ─────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct AnthropicRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub system: Option<Value>, // string or array of content blocks
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    #[allow(dead_code)]
    pub top_k: Option<f64>, // ignored by Chat Completion; accepted for API compatibility
    pub stream: Option<bool>,
    pub tools: Option<Vec<AnthropicTool>>,
    pub tool_choice: Option<Value>,
    pub stop_sequences: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value, // string or array of content blocks
}

#[derive(Debug, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Option<Value>,
}

// ─── Token count handler ─────────────────────────────────────────────────────

/// Handler for POST /v1/messages/count_tokens.
/// The claude CLI calls this (often many in parallel) for the `context` command.
/// We cannot forward to the backend because concurrent real API calls trigger
/// rate limiting that cascades to actual chat requests. Instead we count
/// tokens locally with a two-track heuristic that keeps the estimate sane for
/// both CJK and ASCII content:
///
/// - non-ASCII chars (CJK etc.)  → 1 token per Unicode scalar
/// - ASCII chars (English/JSON)  → 1 token per 4 bytes (OpenAI/Anthropic
///   tokenizers average roughly this for English text)
///
/// The two are summed; structural JSON keys are excluded on purpose and a
/// minimum of 1 is returned so a call never reports zero.
pub async fn count_tokens(
    State(_state): State<AppState>,
    Json(req): Json<AnthropicRequest>,
) -> Response {
    /// Walks the JSON value tree, accumulating (ascii_bytes, non_ascii_chars)
    /// from every string *value* encountered (object keys are skipped because
    /// they are our own wire-protocol scaffolding, not user content).
    fn accumulate(v: &Value, ascii_bytes: &mut u32, non_ascii_chars: &mut u32) {
        match v {
            Value::String(s) => {
                for ch in s.chars() {
                    if ch.is_ascii() {
                        *ascii_bytes += 1;
                    } else {
                        *non_ascii_chars += 1;
                    }
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    accumulate(item, ascii_bytes, non_ascii_chars);
                }
            }
            Value::Object(obj) => {
                for value in obj.values() {
                    accumulate(value, ascii_bytes, non_ascii_chars);
                }
            }
            _ => {}
        }
    }

    let body = json!({
        "system": req.system,
        "messages": req.messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
        "tools": req.tools.as_ref().map(|t| json!(t.iter().map(|tool| json!({"name": tool.name, "description": tool.description, "input_schema": tool.input_schema})).collect::<Vec<_>>())),
    });

    let mut ascii_bytes: u32 = 0;
    let mut non_ascii_chars: u32 = 0;
    accumulate(&body, &mut ascii_bytes, &mut non_ascii_chars);

    let input_tokens = (ascii_bytes / 4 + non_ascii_chars).max(1);
    crate::plog!(
        "[proxy/claude] count_tokens local={} (ascii_bytes={}, non_ascii_chars={})",
        input_tokens,
        ascii_bytes,
        non_ascii_chars
    );
    Json(json!({ "input_tokens": input_tokens })).into_response()
}

// ─── Main handler ────────────────────────────────────────────────────────────

pub async fn handle(
    State(state): State<AppState>,
    Json(req): Json<AnthropicRequest>,
) -> Response {
    let streaming = req.stream.unwrap_or(false);
    let original_model = req.model.clone();
    crate::plog!(
        "[proxy/claude] model={} stream={} messages={}",
        original_model,
        streaming,
        req.messages.len()
    );
    let chat_req = to_chat_request(&state.config.backend.model, req, streaming);

    let result = state
        .client
        .post(format!(
            "{}/chat/completions",
            state.config.backend.base_url.trim_end_matches('/')
        ))
        .header("Authorization", format!("Bearer {}", state.config.backend.api_key))
        .header("Content-Type", "application/json")
        .json(&chat_req)
        .send()
        .await;

    match result {
        Err(e) => error_response(e.to_string()),
        Ok(resp) => {
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                crate::plog!("[proxy/claude] backend error {}: {}", status, body);
                return (status, body).into_response();
            }
            if streaming {
                handle_stream(resp, original_model).await
            } else {
                handle_blocking(resp, original_model).await
            }
        }
    }
}

// ─── Non-streaming ───────────────────────────────────────────────────────────

async fn handle_blocking(resp: reqwest::Response, model: String) -> Response {
    match resp.json::<ChatResponse>().await {
        Err(e) => error_response(e.to_string()),
        Ok(chat) => {
            let response = chat_to_anthropic(&chat, &model);
            Json(response).into_response()
        }
    }
}

fn chat_to_anthropic(chat: &ChatResponse, model: &str) -> Value {
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    let choice = chat.choices.first();
    let finish = choice
        .and_then(|c| c.finish_reason.as_deref())
        .unwrap_or("stop");

    let mut content_blocks: Vec<Value> = vec![];

    // Text
    let text = choice
        .map(|c| content_to_string(&c.message.content))
        .unwrap_or_default();
    if !text.is_empty() {
        content_blocks.push(json!({"type": "text", "text": text}));
    }

    // Tool calls
    if let Some(tcs) = choice.and_then(|c| c.message.tool_calls.as_ref()) {
        for tc in tcs {
            let input: Value = serde_json::from_str(&tc.function.arguments)
                .unwrap_or(Value::Object(Default::default()));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": input
            }));
        }
    }

    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": model,
        "stop_reason": finish_reason_to_anthropic(finish),
        "stop_sequence": null,
        "usage": {
            "input_tokens": chat.usage.prompt_tokens,
            "output_tokens": chat.usage.completion_tokens
        }
    })
}

// ─── Streaming ───────────────────────────────────────────────────────────────

/// Tracks the state of a single tool_use block during streaming.
struct ToolBlockState {
    tool_use_id: String,
    name: String,
    started: bool,
    closed: bool,
    block_index: u32,
}

async fn handle_stream(resp: reqwest::Response, model: String) -> Response {
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    let stream = async_stream::stream! {
        // State
        let mut text_block_started = false;
        let mut text_block_closed = false;
        let mut current_block_index: u32 = 0;
        // tool_call index → block state
        let mut tool_states: Vec<ToolBlockState> = Vec::new();
        let mut finished = false;
        let mut next_block_index: u32 = 0;

        // ── message_start ────────────────────────────────────────────────────
        let start_event = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        });
        yield Ok::<Event, Infallible>(
            Event::default().event("message_start").data(start_event.to_string())
        );

        // Stream chunks
        let chunk_stream = parse_chat_stream(resp);
        futures::pin_mut!(chunk_stream);

        while let Some(chunk) = chunk_stream.next().await {
            let choice = match chunk.choices.first() {
                Some(c) => c,
                None => continue,
            };

            // ── Text delta ───────────────────────────────────────────────────
            if let Some(ref content) = choice.delta.content
                && !content.is_empty()
            {
                if !text_block_started {
                    text_block_started = true;
                    current_block_index = next_block_index;
                    next_block_index += 1;

                    let block_start = json!({
                        "type": "content_block_start",
                        "index": current_block_index,
                        "content_block": {"type": "text", "text": ""}
                    });
                    yield Ok(Event::default().event("content_block_start").data(block_start.to_string()));
                }

                let delta = json!({
                    "type": "content_block_delta",
                    "index": current_block_index,
                    "delta": {"type": "text_delta", "text": content}
                });
                yield Ok(Event::default().event("content_block_delta").data(delta.to_string()));
            }

            // ── Tool call deltas ─────────────────────────────────────────────
            if let Some(ref tc_deltas) = choice.delta.tool_calls {
                for tc in tc_deltas {
                    let idx = tc.index as usize;

                    // Extract data from this delta up front.
                    let delta_id = tc.id.clone().unwrap_or_default();
                    let delta_name = tc.function.as_ref().and_then(|f| f.name.clone()).unwrap_or_default();
                    let delta_args = tc.function.as_ref().and_then(|f| f.arguments.clone()).unwrap_or_default();

                    // Ensure slot exists.
                    while tool_states.len() <= idx {
                        tool_states.push(ToolBlockState {
                            tool_use_id: String::new(),
                            name: String::new(),
                            started: false,
                            closed: false,
                            block_index: 0,
                        });
                    }

                    // Fill in metadata if present in this delta.
                    if !delta_id.is_empty() {
                        tool_states[idx].tool_use_id = delta_id.clone();
                    }
                    if !delta_name.is_empty() {
                        tool_states[idx].name = delta_name.clone();
                    }

                    // First time we have both id and name → start the block.
                    if !tool_states[idx].started
                        && !tool_states[idx].tool_use_id.is_empty()
                        && !tool_states[idx].name.is_empty()
                    {
                        // Anthropic requires content blocks to be serialized one at a
                        // time. Before opening this new tool_use block, close the text
                        // block (if any) and every previously-opened tool_use block
                        // that is still open. Chat Completion tool_calls can be
                        // multiplexed across indices, so there can legitimately be
                        // multiple still-open blocks at this point.
                        if text_block_started && !text_block_closed {
                            let stop = json!({"type": "content_block_stop", "index": current_block_index});
                            yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                            text_block_closed = true;
                        }

                        // Collect block_indexes to close first to sidestep the borrow.
                        let to_close: Vec<u32> = tool_states
                            .iter()
                            .filter(|t| t.started && !t.closed)
                            .map(|t| t.block_index)
                            .collect();
                        for bi in to_close {
                            let stop = json!({"type": "content_block_stop", "index": bi});
                            yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                        }
                        for t in tool_states.iter_mut() {
                            if t.started && !t.closed {
                                t.closed = true;
                            }
                        }

                        tool_states[idx].block_index = next_block_index;
                        next_block_index += 1;
                        tool_states[idx].started = true;
                        tool_states[idx].closed = false;

                        let block_start = json!({
                            "type": "content_block_start",
                            "index": tool_states[idx].block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": &tool_states[idx].tool_use_id,
                                "name": &tool_states[idx].name,
                                "input": {}
                            }
                        });
                        yield Ok(Event::default().event("content_block_start").data(block_start.to_string()));
                    }

                    // Emit args delta.
                    if tool_states[idx].started
                        && !tool_states[idx].closed
                        && !delta_args.is_empty()
                    {
                        let block_idx = tool_states[idx].block_index;
                        let delta = json!({
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {"type": "input_json_delta", "partial_json": delta_args}
                        });
                        yield Ok(Event::default().event("content_block_delta").data(delta.to_string()));
                    }
                }
            }

            // ── Finish ───────────────────────────────────────────────────────
            if let Some(ref finish) = choice.finish_reason {
                finished = true;
                let stop_reason = finish_reason_to_anthropic(finish);

                // Close any still-open blocks: the text block (if the backend never
                // emitted any tool_calls) and every started-but-not-yet-closed
                // tool_use block.
                if text_block_started && !text_block_closed {
                    let stop = json!({"type": "content_block_stop", "index": current_block_index});
                    yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                    text_block_closed = true;
                }

                let to_close: Vec<u32> = tool_states
                    .iter()
                    .filter(|t| t.started && !t.closed)
                    .map(|t| t.block_index)
                    .collect();
                for bi in to_close {
                    let stop = json!({"type": "content_block_stop", "index": bi});
                    yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                }
                for t in tool_states.iter_mut() {
                    if t.started && !t.closed {
                        t.closed = true;
                    }
                }

                let output_tokens = chunk.usage.as_ref().map(|u| u.completion_tokens).unwrap_or(0);
                let input_tokens = chunk.usage.as_ref().map(|u| u.prompt_tokens).unwrap_or(0);

                let msg_delta = json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": null
                    },
                    "usage": {"output_tokens": output_tokens, "input_tokens": input_tokens}
                });
                yield Ok(Event::default().event("message_delta").data(msg_delta.to_string()));

                yield Ok(Event::default().event("message_stop").data(r#"{"type":"message_stop"}"#));
                break;
            }
        }

        // Safety net: if the backend stream ended without a finish_reason chunk
        // (connection dropped, backend error mid-stream, etc.), close any open
        // content blocks so the client isn't left waiting forever.
        if !finished {
            crate::plog!("[proxy/claude] stream ended without finish_reason — sending cleanup events");
            if text_block_started && !text_block_closed {
                let stop = json!({"type": "content_block_stop", "index": current_block_index});
                yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
            }
            let to_close: Vec<u32> = tool_states
                .iter()
                .filter(|t| t.started && !t.closed)
                .map(|t| t.block_index)
                .collect();
            for bi in to_close {
                let stop = json!({"type": "content_block_stop", "index": bi});
                yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
            }
            let msg_delta = json!({
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                "usage": {"output_tokens": 0, "input_tokens": 0}
            });
            yield Ok(Event::default().event("message_delta").data(msg_delta.to_string()));
            yield Ok(Event::default().event("message_stop").data(r#"{"type":"message_stop"}"#));
        }
    };

    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

// ─── Request conversion ──────────────────────────────────────────────────────

fn to_chat_request(backend_model: &str, req: AnthropicRequest, streaming: bool) -> ChatRequest {
    let mut messages: Vec<ChatMessage> = vec![];

    // system → system message
    if let Some(system) = req.system {
        let content = match system {
            Value::String(s) => Value::String(s),
            Value::Array(blocks) => {
                // Extract text from content blocks
                let text = blocks
                    .iter()
                    .filter_map(|b| {
                        if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                            b.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                Value::String(text)
            }
            other => other,
        };
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(content),
            ..Default::default()
        });
    }

    // Convert Anthropic messages
    for msg in req.messages {
        messages.extend(anthropic_message_to_chat(msg));
    }

    // Tools
    let tools = req.tools.map(|ts| {
        ts.into_iter()
            .map(|t| ChatTool {
                tool_type: "function".to_string(),
                function: FunctionDef {
                    name: t.name,
                    description: t.description,
                    parameters: t.input_schema,
                    strict: None,
                },
            })
            .collect::<Vec<_>>()
    });

    let tool_choice = req.tool_choice.map(anthropic_tool_choice_to_chat);

    // stop_sequences → stop
    let stop = req.stop_sequences.and_then(|seqs| {
        if seqs.is_empty() {
            None
        } else {
            Some(Value::Array(seqs.into_iter().map(Value::String).collect()))
        }
    });

    ChatRequest {
        model: backend_model.to_string(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        stream: if streaming { Some(true) } else { Some(false) },
        stream_options: if streaming {
            Some(StreamOptions { include_usage: true })
        } else {
            None
        },
        tools: if tools.as_ref().map(|v| v.is_empty()).unwrap_or(true) {
            None
        } else {
            tools
        },
        tool_choice,
        stop,
    }
}

/// Convert a single Anthropic message to one or more Chat Completion messages.
/// Handles tool_use blocks (assistant calling tools) and tool_result blocks (user providing results).
fn anthropic_message_to_chat(msg: AnthropicMessage) -> Vec<ChatMessage> {
    match msg.content {
        Value::String(s) => vec![ChatMessage {
            role: msg.role,
            content: Some(Value::String(s)),
            ..Default::default()
        }],
        Value::Array(blocks) => {
            if msg.role == "user" {
                // Check for tool_result blocks
                let has_tool_result = blocks
                    .iter()
                    .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result"));

                if has_tool_result {
                    // Each tool_result becomes a separate tool message
                    let mut out: Vec<ChatMessage> = vec![];
                    let mut text_parts: Vec<String> = vec![];

                    for block in &blocks {
                        let btype = block.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        match btype {
                            "tool_result" => {
                                let tool_use_id = block
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let content = match block.get("content") {
                                    Some(Value::String(s)) => s.clone(),
                                    Some(Value::Array(parts)) => parts
                                        .iter()
                                        .filter_map(|p| {
                                            if p.get("type").and_then(|t| t.as_str())
                                                == Some("text")
                                            {
                                                p.get("text")
                                                    .and_then(|t| t.as_str())
                                                    .map(|s| s.to_string())
                                            } else {
                                                None
                                            }
                                        })
                                        .collect::<Vec<_>>()
                                        .join(""),
                                    _ => String::new(),
                                };
                                out.push(ChatMessage {
                                    role: "tool".to_string(),
                                    content: Some(Value::String(content)),
                                    tool_call_id: Some(tool_use_id),
                                    ..Default::default()
                                });
                            }
                            "text" => {
                                if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            _ => {}
                        }
                    }

                    // Prepend user text if any
                    if !text_parts.is_empty() {
                        out.insert(
                            0,
                            ChatMessage {
                                role: "user".to_string(),
                                content: Some(Value::String(text_parts.join("\n"))),
                                ..Default::default()
                            },
                        );
                    }
                    return out;
                }

                // Regular user message — just join text blocks
                let text = blocks
                    .iter()
                    .filter_map(|b| {
                        if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                            b.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("");

                return vec![ChatMessage {
                    role: "user".to_string(),
                    content: Some(Value::String(text)),
                    ..Default::default()
                }];
            }

            // assistant role — may have text and tool_use blocks
            let mut text_parts: Vec<String> = vec![];
            let mut tool_calls: Vec<ToolCall> = vec![];

            for block in &blocks {
                let btype = block.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match btype {
                    "text" => {
                        if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                            text_parts.push(t.to_string());
                        }
                    }
                    "tool_use" => {
                        let id = block
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let name = block
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let arguments = block
                            .get("input")
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "{}".to_string());
                        tool_calls.push(ToolCall {
                            id,
                            call_type: "function".to_string(),
                            function: FunctionCall { name, arguments },
                        });
                    }
                    _ => {}
                }
            }

            let content_val = if text_parts.is_empty() {
                None
            } else {
                Some(Value::String(text_parts.join("")))
            };

            vec![ChatMessage {
                role: "assistant".to_string(),
                content: content_val,
                tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
                ..Default::default()
            }]
        }
        other => vec![ChatMessage {
            role: msg.role,
            content: Some(other),
            ..Default::default()
        }],
    }
}

// ─── Error helpers ───────────────────────────────────────────────────────────

fn error_response(msg: String) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({"type": "error", "error": {"type": "proxy_error", "message": msg}})),
    )
        .into_response()
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::convert::{ChatChoice, ChatUsage};

    // ── anthropic_message_to_chat ───────────────────────────────────────────

    #[test]
    fn string_content_flows_through_unchanged() {
        let msg = AnthropicMessage {
            role: "user".into(),
            content: Value::String("hi".into()),
        };
        let out = anthropic_message_to_chat(msg);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].role, "user");
        assert_eq!(out[0].content, Some(Value::String("hi".into())));
    }

    #[test]
    fn user_text_blocks_are_joined() {
        let msg = AnthropicMessage {
            role: "user".into(),
            content: json!([
                {"type": "text", "text": "part1 "},
                {"type": "text", "text": "part2"}
            ]),
        };
        let out = anthropic_message_to_chat(msg);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].content, Some(Value::String("part1 part2".into())));
    }

    #[test]
    fn tool_result_becomes_tool_role_with_call_id() {
        let msg = AnthropicMessage {
            role: "user".into(),
            content: json!([{
                "type": "tool_result",
                "tool_use_id": "call_abc",
                "content": "the answer is 42"
            }]),
        };
        let out = anthropic_message_to_chat(msg);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].role, "tool");
        assert_eq!(out[0].tool_call_id.as_deref(), Some("call_abc"));
        assert_eq!(
            out[0].content,
            Some(Value::String("the answer is 42".into()))
        );
    }

    #[test]
    fn tool_result_with_text_prelude_produces_user_then_tool() {
        let msg = AnthropicMessage {
            role: "user".into(),
            content: json!([
                {"type": "text", "text": "fyi"},
                {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}
            ]),
        };
        let out = anthropic_message_to_chat(msg);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].role, "user");
        assert_eq!(out[0].content, Some(Value::String("fyi".into())));
        assert_eq!(out[1].role, "tool");
        assert_eq!(out[1].tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn assistant_tool_use_becomes_tool_calls_on_assistant() {
        let msg = AnthropicMessage {
            role: "assistant".into(),
            content: json!([
                {"type": "text", "text": "let me check"},
                {"type": "tool_use", "id": "call_1", "name": "search", "input": {"q": "rust"}}
            ]),
        };
        let out = anthropic_message_to_chat(msg);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].role, "assistant");
        assert_eq!(out[0].content, Some(Value::String("let me check".into())));
        let calls = out[0].tool_calls.as_ref().expect("tool_calls present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "search");
        // `input` is serialized back to a JSON string for Chat Completion.
        let parsed: Value =
            serde_json::from_str(&calls[0].function.arguments).expect("valid json");
        assert_eq!(parsed, json!({"q": "rust"}));
    }

    // ── to_chat_request ──────────────────────────────────────────────────────

    fn mk_req(
        system: Option<Value>,
        messages: Vec<AnthropicMessage>,
        stop_sequences: Option<Vec<String>>,
    ) -> AnthropicRequest {
        AnthropicRequest {
            model: "claude-src".into(),
            messages,
            system,
            max_tokens: Some(64),
            temperature: Some(0.3),
            top_p: None,
            top_k: None,
            stream: Some(false),
            tools: None,
            tool_choice: None,
            stop_sequences,
        }
    }

    #[test]
    fn system_string_becomes_system_message() {
        let req = mk_req(
            Some(Value::String("you are helpful".into())),
            vec![AnthropicMessage {
                role: "user".into(),
                content: Value::String("hi".into()),
            }],
            None,
        );
        let chat = to_chat_request("backend", req, false);
        assert_eq!(chat.model, "backend");
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(
            chat.messages[0].content,
            Some(Value::String("you are helpful".into()))
        );
    }

    #[test]
    fn system_content_blocks_are_joined_with_newline() {
        let req = mk_req(
            Some(json!([
                {"type": "text", "text": "line1"},
                {"type": "text", "text": "line2"}
            ])),
            vec![],
            None,
        );
        let chat = to_chat_request("backend", req, false);
        assert_eq!(
            chat.messages[0].content,
            Some(Value::String("line1\nline2".into()))
        );
    }

    #[test]
    fn stop_sequences_forwarded_as_stop() {
        let req = mk_req(
            None,
            vec![AnthropicMessage {
                role: "user".into(),
                content: Value::String("hi".into()),
            }],
            Some(vec!["END".into(), "STOP".into()]),
        );
        let chat = to_chat_request("backend", req, false);
        assert_eq!(
            chat.stop,
            Some(json!(["END", "STOP"]))
        );
    }

    #[test]
    fn empty_stop_sequences_are_dropped() {
        let req = mk_req(
            None,
            vec![AnthropicMessage {
                role: "user".into(),
                content: Value::String("hi".into()),
            }],
            Some(vec![]),
        );
        let chat = to_chat_request("backend", req, false);
        assert!(chat.stop.is_none());
    }

    // ── chat_to_anthropic ────────────────────────────────────────────────────

    fn mk_chat_response(text: &str, finish: &str) -> ChatResponse {
        ChatResponse {
            id: "chatcmpl-x".into(),
            object: "chat.completion".into(),
            created: 1_700_000_000,
            model: "backend".into(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String(text.into())),
                    ..Default::default()
                },
                finish_reason: Some(finish.into()),
            }],
            usage: ChatUsage {
                prompt_tokens: 7,
                completion_tokens: 2,
                total_tokens: 9,
            },
        }
    }

    #[test]
    fn chat_to_anthropic_maps_length_to_max_tokens() {
        let v = chat_to_anthropic(&mk_chat_response("tr", "length"), "m");
        assert_eq!(v["stop_reason"], "max_tokens");
        assert_eq!(v["usage"]["input_tokens"], 7);
        assert_eq!(v["usage"]["output_tokens"], 2);
    }

    #[test]
    fn chat_to_anthropic_text_block_present_when_nonempty() {
        let v = chat_to_anthropic(&mk_chat_response("hello", "stop"), "m");
        let blocks = v["content"].as_array().expect("content array");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], "hello");
    }

    #[test]
    fn chat_to_anthropic_tool_calls_become_tool_use_blocks_with_parsed_input() {
        let mut chat = mk_chat_response("", "tool_calls");
        chat.choices[0].message.tool_calls = Some(vec![ToolCall {
            id: "call_1".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "search".into(),
                arguments: "{\"q\":\"rust\"}".into(),
            },
        }]);
        let v = chat_to_anthropic(&chat, "m");
        let blocks = v["content"].as_array().expect("content array");
        // Empty text → no text block, only tool_use.
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "tool_use");
        assert_eq!(blocks[0]["id"], "call_1");
        assert_eq!(blocks[0]["name"], "search");
        assert_eq!(blocks[0]["input"], json!({"q": "rust"}));
        assert_eq!(v["stop_reason"], "tool_use");
    }

    #[test]
    fn chat_to_anthropic_invalid_tool_arguments_yield_empty_object() {
        let mut chat = mk_chat_response("", "tool_calls");
        chat.choices[0].message.tool_calls = Some(vec![ToolCall {
            id: "call_2".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "noop".into(),
                arguments: "not-json-at-all".into(),
            },
        }]);
        let v = chat_to_anthropic(&chat, "m");
        let blocks = v["content"].as_array().expect("content array");
        assert_eq!(blocks[0]["input"], json!({}));
    }
}
