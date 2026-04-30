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
/// rate limiting that cascades to actual chat requests.  Instead we count
/// tokens locally: each Unicode scalar counts as 1 token (good approximation
/// for CJK), and ASCII words are split on whitespace (~1.3 chars/token).
pub async fn count_tokens(
    State(_state): State<AppState>,
    Json(req): Json<AnthropicRequest>,
) -> Response {
    fn char_count(v: &Value) -> u32 {
        match v {
            Value::String(s) => s.chars().count() as u32,
            Value::Array(arr) => arr.iter().map(char_count).sum(),
            Value::Object(obj) => obj.values().map(char_count).sum(),
            _ => 0,
        }
    }

    let body = json!({
        "system": req.system,
        "messages": req.messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
        "tools": req.tools.as_ref().map(|t| json!(t.iter().map(|tool| json!({"name": tool.name, "description": tool.description, "input_schema": tool.input_schema})).collect::<Vec<_>>())),
    });
    let input_tokens = (char_count(&body) / 4).max(1);
    crate::plog!("[proxy/claude] count_tokens local={}", input_tokens);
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

async fn handle_stream(resp: reqwest::Response, model: String) -> Response {
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    let stream = async_stream::stream! {
        // State
        let mut text_block_started = false;
        let mut accumulated_text = String::new();
        let mut current_block_index: u32 = 0;

        // tool_calls: index → (tool_use_id, name, accumulated_json, started, block_index)
        let mut tool_states: Vec<(String, String, String, bool, u32)> = Vec::new();
        let mut finished = false;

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
                "usage": {"input_tokens": 0, "output_tokens": 1}
            }
        });
        yield Ok::<Event, Infallible>(
            Event::default().event("message_start").data(start_event.to_string())
        );

        // ── ping ─────────────────────────────────────────────────────────────
        yield Ok(Event::default().event("ping").data(r#"{"type":"ping"}"#));

        // Stream chunks
        let chunk_stream = parse_chat_stream(resp);
        futures::pin_mut!(chunk_stream);

        while let Some(chunk) = chunk_stream.next().await {
            let choice = match chunk.choices.first() {
                Some(c) => c,
                None => continue,
            };

            // ── Text delta ───────────────────────────────────────────────────
            if let Some(ref content) = choice.delta.content {
                if !content.is_empty() {
                    if !text_block_started {
                        text_block_started = true;
                        current_block_index = 0;

                        let block_start = json!({
                            "type": "content_block_start",
                            "index": current_block_index,
                            "content_block": {"type": "text", "text": ""}
                        });
                        yield Ok(Event::default().event("content_block_start").data(block_start.to_string()));
                    }

                    accumulated_text.push_str(content);
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": current_block_index,
                        "delta": {"type": "text_delta", "text": content}
                    });
                    yield Ok(Event::default().event("content_block_delta").data(delta.to_string()));
                }
            }

            // ── Tool call deltas ─────────────────────────────────────────────
            if let Some(ref tc_deltas) = choice.delta.tool_calls {
                for tc in tc_deltas {
                    let idx = tc.index as usize;

                    while tool_states.len() <= idx {
                        tool_states.push((String::new(), String::new(), String::new(), false, 0));
                    }

                    let (ref mut tool_use_id, ref mut name, ref mut json_acc, ref mut started, ref mut block_idx) =
                        tool_states[idx];

                    if let Some(ref id) = tc.id {
                        *tool_use_id = id.clone();
                    }
                    if let Some(ref f) = tc.function {
                        if let Some(ref n) = f.name {
                            *name = n.clone();
                        }
                        if let Some(ref a) = f.arguments {
                            json_acc.push_str(a);
                        }
                    }

                    if !*started && !tool_use_id.is_empty() && !name.is_empty() {
                        *started = true;
                        // Close text block if open
                        if text_block_started {
                            let stop = json!({"type": "content_block_stop", "index": 0u32});
                            yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                        }

                        let next_idx = if text_block_started { idx as u32 + 1 } else { idx as u32 };
                        *block_idx = next_idx;

                        let block_start = json!({
                            "type": "content_block_start",
                            "index": next_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": tool_use_id,
                                "name": name,
                                "input": {}
                            }
                        });
                        yield Ok(Event::default().event("content_block_start").data(block_start.to_string()));
                    }

                    if *started {
                        if let Some(ref f) = tc.function {
                            if let Some(ref a) = f.arguments {
                                if !a.is_empty() {
                                    let delta = json!({
                                        "type": "content_block_delta",
                                        "index": block_idx,
                                        "delta": {"type": "input_json_delta", "partial_json": a}
                                    });
                                    yield Ok(Event::default().event("content_block_delta").data(delta.to_string()));
                                }
                            }
                        }
                    }
                }
            }

            // ── Finish ───────────────────────────────────────────────────────
            if let Some(ref finish) = choice.finish_reason {
                finished = true;
                let stop_reason = finish_reason_to_anthropic(finish);

                // Close last open block
                if tool_states.iter().any(|t| t.3) {
                    // Close the last tool use block
                    if let Some(last) = tool_states.iter().filter(|t| t.3).last() {
                        let stop = json!({"type": "content_block_stop", "index": last.4});
                        yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                    }
                } else if text_block_started {
                    let stop = json!({"type": "content_block_stop", "index": 0u32});
                    yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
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
            if text_block_started {
                let stop = json!({"type": "content_block_stop", "index": 0u32});
                yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
            }
            for (_, _, _, started, block_idx) in &tool_states {
                if *started {
                    let stop = json!({"type": "content_block_stop", "index": block_idx});
                    yield Ok(Event::default().event("content_block_stop").data(stop.to_string()));
                }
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
