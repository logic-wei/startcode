/// Proxy handler for the OpenAI Responses API (POST /v1/responses).
///
/// Converts Responses API ↔ Chat Completion API so that the codex CLI
/// (which only speaks the Responses API) can use any Chat Completion backend.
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
        content_to_string, normalize_content_parts, parse_chat_stream,
        responses_tool_choice_to_chat, ChatMessage, ChatRequest, ChatResponse, ChatTool,
        FunctionDef, StreamOptions,
    },
    AppState,
};

// ─── Responses API request types ────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    #[serde(default)]
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stream: Option<bool>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
}

// ─── Main handler ────────────────────────────────────────────────────────────

pub async fn handle(State(state): State<AppState>, Json(req): Json<ResponsesRequest>) -> Response {
    let streaming = req.stream.unwrap_or(false);
    let original_model = req.model.clone();
    let input_len = match &req.input {
        Value::Array(a) => a.len(),
        Value::String(_) => 1,
        _ => 0,
    };
    crate::plog!("[proxy/codex] model={} stream={} input_items={}", original_model, streaming, input_len);
    // Log full input for multi-turn debugging
    if input_len > 3
        && let Value::Array(ref items) = req.input
    {
        for (i, item) in items.iter().enumerate() {
            let t = item.get("type").and_then(|v| v.as_str()).unwrap_or("?");
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("?");
            let content = item.get("content").map(|c| c.to_string()).unwrap_or_default();
            crate::plog!("[proxy/codex]   input[{}] type={} role={} content={}",
                i, t, role, &content[..content.len().min(120)]);
        }
    }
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
                crate::plog!("[proxy/codex] backend error {}: {}", status, body);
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
            let response = chat_to_responses(&chat, &model);
            Json(response).into_response()
        }
    }
}

fn chat_to_responses(chat: &ChatResponse, model: &str) -> Value {
    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    let choice = chat.choices.first();
    let text = choice
        .map(|c| content_to_string(&c.message.content))
        .unwrap_or_default();

    let finish = choice
        .and_then(|c| c.finish_reason.as_deref())
        .unwrap_or("stop");

    let mut output_items: Vec<Value> = vec![];

    // Text content
    if !text.is_empty() || choice.and_then(|c| c.message.tool_calls.as_ref()).is_none() {
        output_items.push(json!({
            "type": "message",
            "id": msg_id,
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}]
        }));
    }

    // Tool calls
    if let Some(tcs) = choice.and_then(|c| c.message.tool_calls.as_ref()) {
        for tc in tcs {
            let item_id = format!("fc_{}", Uuid::new_v4().simple());
            output_items.push(json!({
                "type": "function_call",
                "id": item_id,
                "call_id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
                "status": "completed"
            }));
        }
    }

    let status = if finish == "length" { "incomplete" } else { "completed" };

    json!({
        "id": resp_id,
        "object": "response",
        "created_at": chat.created,
        "status": status,
        "model": model,
        "output": output_items,
        "usage": {
            "input_tokens": chat.usage.prompt_tokens,
            "output_tokens": chat.usage.completion_tokens,
            "total_tokens": chat.usage.total_tokens
        }
    })
}

// ─── Streaming ───────────────────────────────────────────────────────────────

/// Tracks the state of a single streaming function_call output item.
/// `output_index` is the global Responses API output index assigned when the
/// block was opened; it must remain stable for every delta / done event
/// referring to this item.
struct FnCallState {
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    started: bool,
    output_index: u32,
}

impl FnCallState {
    fn empty() -> Self {
        Self {
            item_id: String::new(),
            call_id: String::new(),
            name: String::new(),
            arguments: String::new(),
            started: false,
            output_index: 0,
        }
    }
}

async fn handle_stream(resp: reqwest::Response, model: String) -> Response {
    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;

    let stream = async_stream::stream! {
        // Text item state. If text is present it is always emitted before any
        // function_call, so its output_index is typically 0.
        let mut text_item_id = String::new();
        let mut text_started = false;
        let mut text_output_index: u32 = 0;
        let mut accumulated_text = String::new();

        // One FnCallState per Chat Completion tool_call index.
        let mut tool_states: Vec<FnCallState> = Vec::new();
        // Next global Responses API output_index to assign.
        let mut next_output_index: u32 = 0;
        let mut finished = false;

        // Send response.created
        let created_event = json!({
            "type": "response.created",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": model,
                "output": []
            }
        });
        yield Ok::<Event, Infallible>(
            Event::default().event("response.created").data(created_event.to_string())
        );

        // Send response.in_progress — required by the Responses API streaming spec.
        // Without this event codex's UI stays in "waiting" state and doesn't render
        // text deltas incrementally; it only updates when response.completed arrives.
        let in_progress_event = json!({
            "type": "response.in_progress",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": model,
                "output": []
            }
        });
        yield Ok::<Event, Infallible>(
            Event::default().event("response.in_progress").data(in_progress_event.to_string())
        );

        // Stream chunks
        let chunk_stream = parse_chat_stream(resp);
        futures::pin_mut!(chunk_stream);

        while let Some(chunk) = chunk_stream.next().await {
            let choice = match chunk.choices.first() {
                Some(c) => c,
                None => continue,
            };

            // ── Text delta ──────────────────────────────────────────────────
            if let Some(ref content) = choice.delta.content
                && !content.is_empty()
            {
                if !text_started {
                    text_item_id = format!("msg_{}", Uuid::new_v4().simple());
                    text_started = true;
                    text_output_index = next_output_index;
                    next_output_index += 1;

                    let added = json!({
                        "type": "response.output_item.added",
                        "output_index": text_output_index,
                        "item": {
                            "type": "message",
                            "id": text_item_id,
                            "status": "in_progress",
                            "role": "assistant",
                            "content": []
                        }
                    });
                    yield Ok(Event::default().event("response.output_item.added").data(added.to_string()));

                    let part_added = json!({
                        "type": "response.content_part.added",
                        "item_id": text_item_id,
                        "output_index": text_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": ""}
                    });
                    yield Ok(Event::default().event("response.content_part.added").data(part_added.to_string()));
                }

                accumulated_text.push_str(content);
                let delta_event = json!({
                    "type": "response.output_text.delta",
                    "item_id": text_item_id,
                    "output_index": text_output_index,
                    "content_index": 0,
                    "delta": content
                });
                yield Ok(Event::default().event("response.output_text.delta").data(delta_event.to_string()));
            }

            // ── Tool call deltas ─────────────────────────────────────────────
            if let Some(ref tc_deltas) = choice.delta.tool_calls {
                for tc in tc_deltas {
                    let idx = tc.index as usize;

                    // Grow tool_states if needed.
                    while tool_states.len() <= idx {
                        tool_states.push(FnCallState::empty());
                    }

                    // Accumulate metadata from this delta.
                    if let Some(ref id) = tc.id {
                        tool_states[idx].call_id = id.clone();
                    }
                    if let Some(ref f) = tc.function {
                        if let Some(ref n) = f.name {
                            tool_states[idx].name = n.clone();
                        }
                        if let Some(ref a) = f.arguments {
                            tool_states[idx].arguments.push_str(a);
                        }
                    }

                    // Open the function_call output item once we know both id and name.
                    if !tool_states[idx].started
                        && !tool_states[idx].call_id.is_empty()
                        && !tool_states[idx].name.is_empty()
                    {
                        tool_states[idx].item_id = format!("fc_{}", Uuid::new_v4().simple());
                        tool_states[idx].started = true;
                        tool_states[idx].output_index = next_output_index;
                        next_output_index += 1;

                        let added = json!({
                            "type": "response.output_item.added",
                            "output_index": tool_states[idx].output_index,
                            "item": {
                                "type": "function_call",
                                "id": tool_states[idx].item_id,
                                "call_id": tool_states[idx].call_id,
                                "name": tool_states[idx].name,
                                "arguments": "",
                                "status": "in_progress"
                            }
                        });
                        yield Ok(Event::default().event("response.output_item.added").data(added.to_string()));
                    }

                    // Emit argument delta using the block's stable global output_index.
                    if tool_states[idx].started
                        && let Some(ref f) = tc.function
                        && let Some(ref a) = f.arguments
                        && !a.is_empty()
                    {
                        let arg_delta = json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": tool_states[idx].item_id,
                            "output_index": tool_states[idx].output_index,
                            "delta": a
                        });
                        yield Ok(Event::default()
                            .event("response.function_call_arguments.delta")
                            .data(arg_delta.to_string()));
                    }
                }
            }

            // ── Finish ───────────────────────────────────────────────────────
            if choice.finish_reason.is_some() {
                finished = true;
                let finish = choice.finish_reason.as_deref().unwrap_or("stop");

                // Close text item.
                if text_started {
                    let done_event = json!({
                        "type": "response.output_text.done",
                        "item_id": text_item_id,
                        "output_index": text_output_index,
                        "content_index": 0,
                        "text": accumulated_text
                    });
                    yield Ok(Event::default().event("response.output_text.done").data(done_event.to_string()));

                    let part_done = json!({
                        "type": "response.content_part.done",
                        "item_id": text_item_id,
                        "output_index": text_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": accumulated_text}
                    });
                    yield Ok(Event::default().event("response.content_part.done").data(part_done.to_string()));

                    let item_done = json!({
                        "type": "response.output_item.done",
                        "output_index": text_output_index,
                        "item": {
                            "type": "message",
                            "id": text_item_id,
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": accumulated_text}]
                        }
                    });
                    yield Ok(Event::default().event("response.output_item.done").data(item_done.to_string()));
                }

                // Close every started tool_call item using its own output_index.
                for tc in &tool_states {
                    if !tc.started { continue; }

                    let args_done = json!({
                        "type": "response.function_call_arguments.done",
                        "item_id": tc.item_id,
                        "output_index": tc.output_index,
                        "arguments": tc.arguments
                    });
                    yield Ok(Event::default()
                        .event("response.function_call_arguments.done")
                        .data(args_done.to_string()));

                    let item_done = json!({
                        "type": "response.output_item.done",
                        "output_index": tc.output_index,
                        "item": {
                            "type": "function_call",
                            "id": tc.item_id,
                            "call_id": tc.call_id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "status": "completed"
                        }
                    });
                    yield Ok(Event::default().event("response.output_item.done").data(item_done.to_string()));
                }

                // Build final output array.
                let mut final_output: Vec<Value> = vec![];
                if text_started {
                    final_output.push(json!({
                        "type": "message",
                        "id": text_item_id,
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": accumulated_text}]
                    }));
                }
                for tc in &tool_states {
                    if !tc.started { continue; }
                    final_output.push(json!({
                        "type": "function_call",
                        "id": tc.item_id,
                        "call_id": tc.call_id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "status": "completed"
                    }));
                }

                let status = if finish == "length" { "incomplete" } else { "completed" };
                let completed = json!({
                    "type": "response.completed",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_at,
                        "status": status,
                        "model": model,
                        "output": final_output,
                        "usage": {
                            "input_tokens": chunk.usage.as_ref().map(|u| u.prompt_tokens).unwrap_or(0),
                            "output_tokens": chunk.usage.as_ref().map(|u| u.completion_tokens).unwrap_or(0),
                            "total_tokens": chunk.usage.as_ref().map(|u| u.total_tokens).unwrap_or(0)
                        }
                    }
                });
                yield Ok(Event::default().event("response.completed").data(completed.to_string()));
                break;
            }
        }

        // Safety net: if the backend stream ended without a finish_reason chunk,
        // send a minimal response.completed so the client isn't left hanging.
        if !finished {
            crate::plog!("[proxy/codex] stream ended without finish_reason — sending cleanup event");
            let mut final_output: Vec<Value> = vec![];
            if text_started {
                final_output.push(json!({
                    "type": "message",
                    "id": text_item_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": accumulated_text}]
                }));
            }
            for tc in &tool_states {
                if !tc.started { continue; }
                final_output.push(json!({
                    "type": "function_call",
                    "id": tc.item_id,
                    "call_id": tc.call_id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "status": "completed"
                }));
            }
            let completed = json!({
                "type": "response.completed",
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": "completed",
                    "model": model,
                    "output": final_output,
                    "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                }
            });
            yield Ok(Event::default().event("response.completed").data(completed.to_string()));
        }
    };

    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

// ─── Request conversion ──────────────────────────────────────────────────────

fn to_chat_request(backend_model: &str, req: ResponsesRequest, streaming: bool) -> ChatRequest {
    let mut messages: Vec<ChatMessage> = vec![];

    // instructions → system message
    if let Some(instructions) = req.instructions
        && !instructions.is_empty()
    {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(instructions)),
            ..Default::default()
        });
    }

    // input → messages
    messages.extend(input_to_messages(req.input));

    // Tools
    let tools = req.tools.map(|ts| {
        ts.into_iter()
            .filter_map(|t| {
                let obj = t.as_object()?;
                let name = obj.get("name")?.as_str()?.to_string();
                let desc = obj.get("description").and_then(|d| d.as_str()).map(|s| s.to_string());
                let params = obj.get("parameters").cloned();
                Some(ChatTool {
                    tool_type: "function".to_string(),
                    function: FunctionDef { name, description: desc, parameters: params, strict: None },
                })
            })
            .collect::<Vec<_>>()
    });

    let tool_choice = req.tool_choice.map(responses_tool_choice_to_chat);

    ChatRequest {
        model: backend_model.to_string(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_output_tokens,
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
        stop: None,
    }
}

fn input_to_messages(input: Value) -> Vec<ChatMessage> {
    match input {
        Value::String(s) => vec![ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(s)),
            ..Default::default()
        }],
        Value::Array(items) => {
            let mut result: Vec<ChatMessage> = vec![];

            for item in items {
                let Some(obj) = item.as_object() else { continue };
                let item_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");

                match item_type {
                    "message" => {
                        let Some(raw_role) = obj.get("role").and_then(|v| v.as_str()) else { continue };
                        let raw_content = obj.get("content").cloned().unwrap_or(Value::Null);

                        // Map "developer" → "system" for backend compatibility.
                        let role = if raw_role == "developer" { "system" } else { raw_role };

                        // Flatten content arrays to a plain string for all non-user roles.
                        // Chat Completion backends only support content arrays for "user".
                        let content_opt = if role == "user" {
                            let normalized = normalize_content_parts(raw_content);
                            match normalized {
                                Value::Null => None,
                                v => Some(v),
                            }
                        } else {
                            let normalized = normalize_content_parts(raw_content);
                            let text = content_to_string(&Some(normalized));
                            if text.is_empty() { None } else { Some(Value::String(text)) }
                        };

                        result.push(ChatMessage {
                            role: role.to_string(),
                            content: content_opt,
                            ..Default::default()
                        });
                    }
                    "function_call" => {
                        // A function_call item is the assistant invoking a tool. In Chat
                        // Completion format this must live inside the assistant message, not
                        // as a separate message. Merge into the preceding assistant message
                        // when possible; otherwise create a new one.
                        let call_id = obj.get("call_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let name    = obj.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let arguments = obj.get("arguments").and_then(|v| v.as_str()).unwrap_or("").to_string();

                        let tool_call = super::convert::ToolCall {
                            id: call_id,
                            call_type: "function".to_string(),
                            function: super::convert::FunctionCall { name, arguments },
                        };

                        // Try to merge with the last assistant message that doesn't already
                        // have conflicting content (i.e., was not a tool-only message forced
                        // from a previous iteration).
                        if let Some(last) = result.last_mut()
                            && last.role == "assistant"
                        {
                            last.tool_calls.get_or_insert_with(Vec::new).push(tool_call);
                            continue;
                        }
                        // No preceding assistant message — create a standalone one.
                        result.push(ChatMessage {
                            role: "assistant".to_string(),
                            content: None,
                            tool_calls: Some(vec![tool_call]),
                            ..Default::default()
                        });
                    }
                    "function_call_output" => {
                        let Some(call_id) = obj.get("call_id").and_then(|v| v.as_str()) else { continue };
                        let output = obj.get("output").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        result.push(ChatMessage {
                            role: "tool".to_string(),
                            content: Some(Value::String(output)),
                            tool_call_id: Some(call_id.to_string()),
                            ..Default::default()
                        });
                    }
                    _ => {}
                }
            }

            result
        }
        _ => vec![],
    }
}

// ─── Error helpers ───────────────────────────────────────────────────────────

fn error_response(msg: String) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({"error": {"message": msg, "type": "proxy_error"}})),
    )
        .into_response()
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::convert::{ChatChoice, ChatUsage};

    fn mk_req(input: Value, instructions: Option<&str>) -> ResponsesRequest {
        ResponsesRequest {
            model: "src-model".into(),
            input,
            instructions: instructions.map(|s| s.to_string()),
            max_output_tokens: Some(128),
            temperature: Some(0.5),
            top_p: None,
            stream: Some(false),
            tools: None,
            tool_choice: None,
        }
    }

    #[test]
    fn to_chat_request_overrides_model_and_copies_sampling_params() {
        let req = mk_req(Value::String("hi".into()), Some("be helpful"));
        let chat = to_chat_request("backend-model", req, false);

        assert_eq!(chat.model, "backend-model");
        assert_eq!(chat.temperature, Some(0.5));
        assert_eq!(chat.max_tokens, Some(128));
        assert_eq!(chat.stream, Some(false));
        // instructions → system + user message
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(chat.messages[1].role, "user");
    }

    #[test]
    fn streaming_request_sets_include_usage() {
        let req = mk_req(Value::String("hi".into()), None);
        let chat = to_chat_request("m", req, true);
        assert_eq!(chat.stream, Some(true));
        assert!(
            chat.stream_options.is_some(),
            "streaming should request usage in final chunk"
        );
    }

    #[test]
    fn input_string_becomes_single_user_message() {
        let msgs = input_to_messages(Value::String("hello".into()));
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].content, Some(Value::String("hello".into())));
    }

    #[test]
    fn developer_role_remapped_to_system() {
        let input = json!([{
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "ctx"}]
        }]);
        let msgs = input_to_messages(input);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, Some(Value::String("ctx".into())));
    }

    #[test]
    fn user_message_keeps_content_array_and_normalizes_parts() {
        let input = json!([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hi"}]
        }]);
        let msgs = input_to_messages(input);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(
            msgs[0].content,
            Some(json!([{"type": "text", "text": "hi"}]))
        );
    }

    #[test]
    fn function_call_merges_into_preceding_assistant_message() {
        let input = json!([
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "calling..."}]
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "search",
                "arguments": "{\"q\":\"rust\"}"
            }
        ]);
        let msgs = input_to_messages(input);
        // Expect a single assistant message carrying both text and tool_calls.
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "assistant");
        assert_eq!(msgs[0].content, Some(Value::String("calling...".into())));
        let calls = msgs[0].tool_calls.as_ref().expect("tool_calls present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "search");
        assert_eq!(calls[0].function.arguments, "{\"q\":\"rust\"}");
    }

    #[test]
    fn function_call_output_becomes_tool_message_with_call_id() {
        let input = json!([{
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "42"
        }]);
        let msgs = input_to_messages(input);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "tool");
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(msgs[0].content, Some(Value::String("42".into())));
    }

    // ── chat_to_responses ────────────────────────────────────────────────────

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
                prompt_tokens: 10,
                completion_tokens: 3,
                total_tokens: 13,
            },
        }
    }

    #[test]
    fn chat_to_responses_maps_length_to_incomplete() {
        let chat = mk_chat_response("partial", "length");
        let v = chat_to_responses(&chat, "exposed-model");
        assert_eq!(v["status"], "incomplete");
        assert_eq!(v["model"], "exposed-model");
        assert_eq!(v["usage"]["input_tokens"], 10);
        assert_eq!(v["usage"]["output_tokens"], 3);
        assert_eq!(v["usage"]["total_tokens"], 13);
    }

    #[test]
    fn chat_to_responses_text_produces_single_message_item() {
        let chat = mk_chat_response("hi there", "stop");
        let v = chat_to_responses(&chat, "m");
        let output = v["output"].as_array().expect("output array");
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"], "message");
        assert_eq!(output[0]["content"][0]["text"], "hi there");
    }

    #[test]
    fn chat_to_responses_with_tool_calls_yields_function_call_items() {
        let mut chat = mk_chat_response("", "tool_calls");
        chat.choices[0].message.tool_calls = Some(vec![super::super::convert::ToolCall {
            id: "call_1".into(),
            call_type: "function".into(),
            function: super::super::convert::FunctionCall {
                name: "search".into(),
                arguments: "{\"q\":\"x\"}".into(),
            },
        }]);
        let v = chat_to_responses(&chat, "m");
        let output = v["output"].as_array().expect("output array");
        // Empty text + tool_calls present → no text message item emitted.
        let fn_calls: Vec<&Value> = output
            .iter()
            .filter(|o| o["type"] == "function_call")
            .collect();
        assert_eq!(fn_calls.len(), 1);
        assert_eq!(fn_calls[0]["call_id"], "call_1");
        assert_eq!(fn_calls[0]["name"], "search");
        assert_eq!(fn_calls[0]["arguments"], "{\"q\":\"x\"}");
    }
}
