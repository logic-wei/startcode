use futures::StreamExt;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

// ─── Custom deserializer: "" → None ─────────────────────────────────────────

fn deserialize_finish_reason<'de, D>(d: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(d)?;
    Ok(opt.filter(|s| !s.is_empty()))
}

// ─── Chat Completion Request ─────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

// ─── Chat Completion Response ────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: ChatUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

// ─── Chat Completion Streaming Chunk ────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    #[serde(default)]
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: DeltaMsg,
    // Treat empty string the same as null — some backends send "" instead of null.
    #[serde(deserialize_with = "deserialize_finish_reason", default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DeltaMsg {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    // Reasoning/thinking tokens from some backends — ignored in conversion.
    #[allow(dead_code)]
    #[serde(default, skip_serializing)]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

// ─── Tool choice conversion helpers ─────────────────────────────────────────

/// Convert Responses API tool_choice to Chat Completion tool_choice.
/// Responses API: "auto" | "required" | "none" | {"type":"function","name":"x"}
pub fn responses_tool_choice_to_chat(v: Value) -> Value {
    match &v {
        Value::String(_) => v,
        Value::Object(obj) => {
            if let Some(name) = obj.get("name").and_then(|n| n.as_str()) {
                serde_json::json!({"type": "function", "function": {"name": name}})
            } else {
                v
            }
        }
        _ => v,
    }
}

/// Convert Anthropic tool_choice to Chat Completion tool_choice.
/// Anthropic: {"type":"auto"} | {"type":"any"} | {"type":"tool","name":"x"} | string
pub fn anthropic_tool_choice_to_chat(v: Value) -> Value {
    match &v {
        Value::String(s) => match s.as_str() {
            "any" => Value::String("required".to_string()),
            other => Value::String(other.to_string()),
        },
        Value::Object(obj) => {
            let tc_type = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
            match tc_type {
                "auto" => Value::String("auto".to_string()),
                "any" => Value::String("required".to_string()),
                "none" => Value::String("none".to_string()),
                "tool" => {
                    let name = obj.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    serde_json::json!({"type": "function", "function": {"name": name}})
                }
                _ => v,
            }
        }
        _ => v,
    }
}

/// Map Chat Completion finish_reason to Anthropic stop_reason.
pub fn finish_reason_to_anthropic(r: &str) -> &'static str {
    match r {
        "stop" => "end_turn",
        "length" => "max_tokens",
        "tool_calls" | "tool_use" => "tool_use",
        "content_filter" => "stop_sequence",
        _ => "end_turn",
    }
}

/// Parse the raw SSE byte stream from the backend into ChatChunk items.
/// Yields each parsed chunk; stops at [DONE].
pub fn parse_chat_stream(
    response: reqwest::Response,
) -> impl futures::Stream<Item = ChatChunk> {
    async_stream::stream! {
        let mut byte_stream = response.bytes_stream();
        let mut buffer = String::new();

        while let Some(chunk) = byte_stream.next().await {
            match chunk {
                Err(e) => {
                    crate::plog!("[proxy/stream] read error: {}", e);
                    break;
                }
                Ok(bytes) => {
                    buffer.push_str(&String::from_utf8_lossy(&bytes));

                    loop {
                        if let Some(pos) = buffer.find("\n\n") {
                            let message = buffer[..pos].to_string();
                            buffer.drain(..pos + 2);

                            for line in message.lines() {
                                if let Some(data) = line.strip_prefix("data: ") {
                                    if data.trim() == "[DONE]" {
                                        return;
                                    }
                                    match serde_json::from_str::<ChatChunk>(data) {
                                        Ok(parsed) => {
                                            let content_preview = parsed.choices.first()
                                                .and_then(|c| c.delta.content.as_deref())
                                                .map(|s| &s[..s.len().min(40)])
                                                .unwrap_or("");
                                            let finish = parsed.choices.first()
                                                .and_then(|c| c.finish_reason.as_deref())
                                                .unwrap_or("");
                                            if !content_preview.is_empty() || !finish.is_empty() {
                                                crate::plog!("[proxy/stream] chunk content={:?} finish={:?}", content_preview, finish);
                                            }
                                            yield parsed;
                                        }
                                        Err(_) if !data.trim().is_empty() => {
                                            crate::plog!("[proxy/stream] unparseable chunk: {}", data);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        // Flush any remaining buffered data that lacked a trailing \n\n
        // (some backends omit the final blank line before closing the connection).
        if !buffer.is_empty() {
            for line in buffer.lines() {
                if let Some(data) = line.strip_prefix("data: ") {
                    if data.trim() == "[DONE]" {
                        return;
                    }
                    if let Ok(parsed) = serde_json::from_str::<ChatChunk>(data) {
                        yield parsed;
                    } else if !data.trim().is_empty() {
                        crate::plog!("[proxy/stream] unparseable trailing chunk: {}", data);
                    }
                }
            }
        }
    }
}

/// Normalize content parts from Responses API (input_text/output_text → text).
pub fn normalize_content_parts(content: Value) -> Value {
    match content {
        Value::Array(parts) => {
            let normalized: Vec<Value> = parts
                .into_iter()
                .map(|part| {
                    if let Value::Object(ref obj) = part {
                        let pt = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        if matches!(pt, "input_text" | "output_text") {
                            let text =
                                obj.get("text").and_then(|t| t.as_str()).unwrap_or("");
                            return serde_json::json!({"type": "text", "text": text});
                        }
                    }
                    part
                })
                .collect();
            Value::Array(normalized)
        }
        other => other,
    }
}

/// Extract plain text from Chat Completion message content.
pub fn content_to_string(content: &Option<Value>) -> String {
    match content {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    p.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        Some(other) => other.to_string(),
    }
}
