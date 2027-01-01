//! The OpenAI message format, as every provider that speaks it needs it: the
//! request, the reply, the server-sent event stream, the role names and the
//! blocking HTTP client. A provider keeps its address, its login, its model list
//! and whatever it adds to or leaves out of the request.

use agent_chat_core::{ChatRequest, ChatResponse, ChatRole, ToolCall};
use anyhow::{anyhow, Context};
use reqwest::blocking::{Client, Response};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read};
use std::time::Duration;

/// Streams number their partial tool calls from 0; an index past this is a
/// malformed stream, not a call list, and must not size a `Vec`.
const MAX_STREAM_TOOL_CALLS: usize = 256;

/// The blocking client. `Client::new()` gives every wait 30 s, which the
/// first byte of a long generation exceeds. The blocking client applies
/// `timeout` to each wait for the server (the response, then each body
/// read), not to the whole request, so this keeps a slow stream open as long
/// as the server keeps sending, and still fails a stalled one.
pub fn http_client() -> anyhow::Result<Client> {
    Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(300))
        .build()
        .context("building HTTP client")
}

/// The name a chat role has on the wire.
pub fn map_role(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
        ChatRole::AgentEvent => "system",
    }
}

/// The message of a top-level `error` a server sends as a stream event
/// instead of an HTTP error status.
pub fn stream_error(event: &Value) -> Option<String> {
    let error = event.get("error")?;
    Some(match error {
        Value::Null => return None,
        Value::String(message) => message.clone(),
        Value::Object(fields) => fields
            .get("message")
            .and_then(|m| m.as_str())
            .map_or_else(|| error.to_string(), str::to_string),
        _ => error.to_string(),
    })
}

/// The error for a reply with a failure status: `api`, the status and the
/// server's body, and how long it asks us to wait when it says so.
pub fn refusal(response: Response, api: &str) -> anyhow::Error {
    let status = response.status();
    let retry_after = response
        .headers()
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .map(|value| format!(" (Retry-After: {value})"))
        .unwrap_or_default();
    let body = response.text().unwrap_or_default();
    anyhow!("{api} {status}: {body}{retry_after}")
}

/// The body of a chat completion request for `model`: the messages, the
/// sampling settings, and the tools when the request enables them. A streamed
/// request also needs `"stream": true`.
pub fn request_payload(model: &str, request: &ChatRequest) -> Value {
    let messages: Vec<Value> = request
        .messages
        .iter()
        .map(|msg| {
            let mut m = json!({ "role": map_role(msg.role), "content": msg.openai_content() });
            if let Some(tid) = &msg.tool_call_id {
                m["tool_call_id"] = json!(tid);
            }
            if !msg.tool_calls.is_empty() {
                m["tool_calls"] =
                    json!(msg.tool_calls.iter().map(|c| json!({
                "id": c.id, "type": "function",
                "function": { "name": c.name, "arguments": c.arguments_json.to_string() }
            })).collect::<Vec<_>>());
            }
            m
        })
        .collect();

    let tools: Vec<Value> = if request.enable_tool_calls {
        request.tools.iter().map(|t| json!({
            "type": "function",
            "function": { "name": t.name, "description": t.description, "parameters": t.parameters_json_schema }
        })).collect()
    } else {
        vec![]
    };

    let mut payload = json!({ "model": model, "messages": messages });
    if let Some(t) = request.temperature {
        payload["temperature"] = json!(t);
    }
    if let Some(p) = request.top_p {
        payload["top_p"] = json!(p);
    }
    if let Some(m) = request.max_tokens {
        payload["max_tokens"] = json!(m);
    }
    if !tools.is_empty() {
        payload["tools"] = Value::Array(tools);
    }
    payload
}

/// The text of the first choice of a whole (not streamed) reply.
pub fn assistant_message(raw: &Value) -> Option<String> {
    raw.get("choices")?
        .as_array()?
        .first()?
        .get("message")?
        .get("content")?
        .as_str()
        .map(|s| s.to_string())
}

/// The tool calls of the first choice of a whole reply.
pub fn parse_tool_calls(raw: &Value) -> Vec<ToolCall> {
    raw.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .and_then(|t| t.as_array())
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| {
                    let id = call.get("id")?.as_str()?.to_string();
                    let func = call.get("function")?;
                    let name = func.get("name")?.as_str()?.to_string();
                    let args = match func.get("arguments") {
                        Some(Value::String(s)) => {
                            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
                        }
                        Some(v) => v.clone(),
                        None => json!({}),
                    };
                    Some(ToolCall {
                        id,
                        name,
                        arguments_json: args,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A whole (not streamed) reply.
pub fn parse_reply(raw: Value) -> ChatResponse {
    let message = assistant_message(&raw);
    reply(raw, message)
}

/// A whole reply whose text the caller has already read, for a provider that
/// puts more than `content` into it.
pub fn reply(raw: Value, message: Option<String>) -> ChatResponse {
    let tool_calls = parse_tool_calls(&raw);
    let chunks = message
        .as_ref()
        .map(|t| {
            t.chars()
                .collect::<Vec<_>>()
                .chunks(20)
                .map(|c| c.iter().collect())
                .collect()
        })
        .unwrap_or_default();
    let finish_reason = raw
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    ChatResponse {
        assistant_message: message,
        streamed_text_chunks: chunks,
        tool_calls,
        finish_reason,
        raw_response: raw,
    }
}

fn parse_stream_tool_calls(events: &[Value]) -> Vec<ToolCall> {
    #[derive(Default)]
    struct P {
        id: Option<String>,
        name: Option<String>,
        args: String,
    }
    let mut ps: Vec<P> = Vec::new();
    for event in events {
        if let Some(choice) = event
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
        {
            if let Some(delta) = choice.get("delta") {
                if let Some(tc_arr) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tc_arr {
                        let idx = tc
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .map_or(ps.len(), |index| {
                                usize::try_from(index).unwrap_or(usize::MAX)
                            });
                        if idx >= MAX_STREAM_TOOL_CALLS {
                            tracing::warn!(
                                index = idx,
                                "ignoring a tool call delta whose index is out of range"
                            );
                            continue;
                        }
                        while ps.len() <= idx {
                            ps.push(P::default());
                        }
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            ps[idx].id = Some(id.to_string());
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(n) = func.get("name").and_then(|v| v.as_str()) {
                                ps[idx].name = Some(n.to_string());
                            }
                            if let Some(a) = func.get("arguments").and_then(|v| v.as_str()) {
                                ps[idx].args.push_str(a);
                            }
                        }
                    }
                }
            }
        }
    }
    ps.into_iter()
        .filter_map(|p| {
            let id = p.id?;
            let name = p.name?;
            let args = if p.args.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&p.args).unwrap_or(Value::String(p.args))
            };
            Some(ToolCall {
                id,
                name,
                arguments_json: args,
            })
        })
        .collect()
}

/// How a provider's event stream is read.
#[derive(Debug, Clone, Copy)]
pub struct Stream {
    /// What the errors call the API, such as `chat API`.
    pub api: &'static str,
    /// Whether `reasoning_content` is streamed too, between `<think>` tags.
    /// It is shown as it arrives and is not part of the answer's text.
    pub reasoning: bool,
}

/// Puts the server-sent events of a streamed answer together, handing each
/// piece of text to `on_chunk` as it arrives.
pub fn read_stream(
    response: impl Read,
    stream: Stream,
    on_chunk: &mut dyn FnMut(String),
) -> anyhow::Result<ChatResponse> {
    let api = stream.api;
    let mut events = Vec::new();
    let mut chunks = Vec::new();
    let mut full = String::new();
    let mut fr: Option<String> = None;
    let mut done = false;
    let mut thinking = false;
    for line in BufReader::new(response).lines() {
        let line = line.with_context(|| format!("failed reading the {api} stream"))?;
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            done = true;
            break;
        }
        let ev: Value = serde_json::from_str(data)
            .with_context(|| format!("invalid JSON event in the {api} stream"))?;
        if let Some(message) = stream_error(&ev) {
            return Err(anyhow!("{api} stream error: {message}"));
        }
        if let Some(choice) = ev
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
        {
            if fr.is_none() {
                fr = choice
                    .get("finish_reason")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string());
            }
            if let Some(delta) = choice.get("delta") {
                let reasoning = delta
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .filter(|s| stream.reasoning && !s.is_empty());
                if let Some(thought) = reasoning {
                    if thinking {
                        on_chunk(thought.to_string());
                    } else {
                        on_chunk(format!("<think>{thought}"));
                        thinking = true;
                    }
                }
                let texts: Vec<&str> = match delta.get("content") {
                    Some(Value::String(text)) => vec![text.as_str()],
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter_map(|part| part.get("text").and_then(|v| v.as_str()))
                        .collect(),
                    _ => Vec::new(),
                };
                for text in texts.into_iter().filter(|text| !text.is_empty()) {
                    if thinking {
                        on_chunk("</think>".to_string());
                        thinking = false;
                    }
                    full.push_str(text);
                    chunks.push(text.to_string());
                    on_chunk(text.to_string());
                }
            }
        }
        events.push(ev);
        if fr.is_some() {
            break;
        }
    }
    // A finished answer says why it stopped, or ends with `[DONE]` (some
    // servers send only that). Without either the connection ended part way,
    // and what arrived must not pass for the whole answer.
    if fr.is_none() && !done {
        return Err(anyhow!(
            "the {api} stream ended before the answer was complete"
        ));
    }
    if thinking {
        on_chunk("</think>".to_string());
    }
    let tcs = parse_stream_tool_calls(&events);
    Ok(ChatResponse {
        assistant_message: if full.is_empty() { None } else { Some(full) },
        streamed_text_chunks: chunks,
        tool_calls: tcs,
        finish_reason: fr,
        raw_response: Value::Array(events),
    })
}

#[cfg(test)]
mod tests;
