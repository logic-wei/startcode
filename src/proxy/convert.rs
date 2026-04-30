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
///
/// The buffer is kept as raw bytes (not a lossy UTF-8 string) so that
/// multi-byte characters split across TCP reads — common for Chinese text on
/// slow connections — are reassembled correctly instead of being mangled
/// into U+FFFD replacement characters.
pub fn parse_chat_stream(
    response: reqwest::Response,
) -> impl futures::Stream<Item = ChatChunk> {
    async_stream::stream! {
        let mut byte_stream = response.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();

        /// Scan `buf` for the next "\n\n" terminator. Returns the end position
        /// of the terminator (exclusive) if found.
        fn find_delim(buf: &[u8]) -> Option<usize> {
            buf.windows(2).position(|w| w == b"\n\n").map(|p| p + 2)
        }

        while let Some(chunk) = byte_stream.next().await {
            match chunk {
                Err(e) => {
                    crate::plog!("[proxy/stream] read error: {}", e);
                    break;
                }
                Ok(bytes) => {
                    buffer.extend_from_slice(&bytes);

                    while let Some(end) = find_delim(&buffer) {
                        // message = bytes before "\n\n"; drain including the "\n\n".
                        let message_bytes = buffer[..end - 2].to_vec();
                        buffer.drain(..end);

                        // A full SSE event is on a clean boundary, so UTF-8 must
                        // parse cleanly here; fall back to lossy only if a
                        // backend really did send invalid bytes inside an event.
                        let message = match std::str::from_utf8(&message_bytes) {
                            Ok(s) => s.to_string(),
                            Err(_) => {
                                crate::plog!("[proxy/stream] invalid UTF-8 inside an SSE event, falling back to lossy");
                                String::from_utf8_lossy(&message_bytes).into_owned()
                            }
                        };

                        for line in message.lines() {
                            if let Some(data) = line.strip_prefix("data: ") {
                                if data.trim() == "[DONE]" {
                                    return;
                                }
                                match serde_json::from_str::<ChatChunk>(data) {
                                    Ok(parsed) => {
                                        let content_preview = parsed.choices.first()
                                            .and_then(|c| c.delta.content.as_deref())
                                            .map(|s| {
                                                // Truncate on a char boundary to avoid panic.
                                                let end = s.char_indices()
                                                    .nth(40)
                                                    .map(|(i, _)| i)
                                                    .unwrap_or(s.len());
                                                &s[..end]
                                            })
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
                    }
                }
            }
        }

        // Flush any remaining buffered data that lacked a trailing \n\n
        // (some backends omit the final blank line before closing the connection).
        if !buffer.is_empty() {
            let tail = match std::str::from_utf8(&buffer) {
                Ok(s) => s.to_string(),
                Err(_) => String::from_utf8_lossy(&buffer).into_owned(),
            };
            for line in tail.lines() {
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

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ── finish_reason deserializer ──────────────────────────────────────────

    #[test]
    fn empty_finish_reason_becomes_none() {
        let chunk: ChunkChoice =
            serde_json::from_value(json!({"index": 0, "delta": {}, "finish_reason": ""}))
                .expect("deserialize");
        assert!(chunk.finish_reason.is_none());
    }

    #[test]
    fn null_finish_reason_becomes_none() {
        let chunk: ChunkChoice =
            serde_json::from_value(json!({"index": 0, "delta": {}, "finish_reason": null}))
                .expect("deserialize");
        assert!(chunk.finish_reason.is_none());
    }

    #[test]
    fn real_finish_reason_preserved() {
        let chunk: ChunkChoice =
            serde_json::from_value(json!({"index": 0, "delta": {}, "finish_reason": "stop"}))
                .expect("deserialize");
        assert_eq!(chunk.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn chunk_accepts_missing_model_field() {
        let c: ChatChunk = serde_json::from_value(json!({
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "choices": []
        }))
        .expect("deserialize chunk without model");
        assert_eq!(c.model, "");
    }

    // ── tool_choice conversion ──────────────────────────────────────────────

    #[test]
    fn anthropic_any_maps_to_required() {
        let out = anthropic_tool_choice_to_chat(json!({"type": "any"}));
        assert_eq!(out, json!("required"));
    }

    #[test]
    fn anthropic_auto_maps_to_auto_string() {
        let out = anthropic_tool_choice_to_chat(json!({"type": "auto"}));
        assert_eq!(out, json!("auto"));
    }

    #[test]
    fn anthropic_specific_tool_maps_to_function_object() {
        let out = anthropic_tool_choice_to_chat(json!({"type": "tool", "name": "search"}));
        assert_eq!(
            out,
            json!({"type": "function", "function": {"name": "search"}})
        );
    }

    #[test]
    fn anthropic_string_any_maps_to_required() {
        let out = anthropic_tool_choice_to_chat(json!("any"));
        assert_eq!(out, json!("required"));
    }

    #[test]
    fn responses_string_passthrough() {
        let out = responses_tool_choice_to_chat(json!("auto"));
        assert_eq!(out, json!("auto"));
    }

    #[test]
    fn responses_named_tool_maps_to_function_object() {
        let out = responses_tool_choice_to_chat(json!({"type": "function", "name": "search"}));
        assert_eq!(
            out,
            json!({"type": "function", "function": {"name": "search"}})
        );
    }

    // ── finish_reason_to_anthropic ──────────────────────────────────────────

    #[test]
    fn finish_reason_mapping_is_stable() {
        assert_eq!(finish_reason_to_anthropic("stop"), "end_turn");
        assert_eq!(finish_reason_to_anthropic("length"), "max_tokens");
        assert_eq!(finish_reason_to_anthropic("tool_calls"), "tool_use");
        assert_eq!(finish_reason_to_anthropic("tool_use"), "tool_use");
        assert_eq!(finish_reason_to_anthropic("content_filter"), "stop_sequence");
        assert_eq!(finish_reason_to_anthropic("unknown"), "end_turn");
    }

    // ── content normalization ───────────────────────────────────────────────

    #[test]
    fn normalize_input_text_parts_to_plain_text() {
        let input = json!([
            {"type": "input_text", "text": "hello"},
            {"type": "output_text", "text": "world"}
        ]);
        let out = normalize_content_parts(input);
        assert_eq!(
            out,
            json!([
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "world"}
            ])
        );
    }

    #[test]
    fn content_to_string_joins_text_parts_and_ignores_others() {
        let v = json!([
            {"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": "b"}
        ]);
        assert_eq!(content_to_string(&Some(v)), "ab");
    }

    #[test]
    fn content_to_string_handles_plain_string() {
        assert_eq!(
            content_to_string(&Some(Value::String("hi".into()))),
            "hi"
        );
    }

    // ── SSE stream parser helpers ────────────────────────────────────────────

    // We can't easily feed parse_chat_stream a fake reqwest::Response, but the
    // byte-level delimiter scan is the risky part (P1-a fix), so verify the
    // helper logic that `parse_chat_stream` uses internally: splitting on
    // "\n\n" in a Vec<u8> buffer and decoding each chunk as UTF-8.
    //
    // This mirrors the `find_delim` closure in parse_chat_stream to catch any
    // regressions in the delimiter semantics.
    fn find_delim(buf: &[u8]) -> Option<usize> {
        buf.windows(2).position(|w| w == b"\n\n").map(|p| p + 2)
    }

    #[test]
    fn sse_delimiter_splits_on_double_newline() {
        let buf = b"data: a\n\ndata: b\n\n";
        let end = find_delim(buf).expect("first delim");
        assert_eq!(&buf[..end - 2], b"data: a");
        let rest = &buf[end..];
        let end2 = find_delim(rest).expect("second delim");
        assert_eq!(&rest[..end2 - 2], b"data: b");
    }

    #[test]
    fn sse_delimiter_absent_when_incomplete() {
        assert!(find_delim(b"data: unterminated\n").is_none());
    }

    #[test]
    fn utf8_reassembles_after_split_on_multibyte_boundary() {
        // "中" encoded as E4 B8 AD — simulate a TCP split mid-character.
        let full = "data: 中\n\n".as_bytes();
        let mid = full.iter().position(|b| *b == 0xB8).unwrap() + 1;
        let (left, right) = full.split_at(mid);
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(left);
        // No full delim yet.
        assert!(find_delim(&buf).is_none());
        buf.extend_from_slice(right);
        let end = find_delim(&buf).expect("complete delim");
        let msg = std::str::from_utf8(&buf[..end - 2]).expect("valid utf8 on boundary");
        assert_eq!(msg, "data: 中");
    }
}
