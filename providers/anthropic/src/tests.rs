use std::io::Read;

use agent_chat_core::{ChatMessage, ChatProvider, ChatRequest, ChatRole, ToolDefinition};
use serde_json::{json, Value};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::{stream::read_stream_response, AnthropicProvider};

/// A server of its own runtime, so that the blocking client is called
/// outside it.
struct Server {
    runtime: tokio::runtime::Runtime,
    server: MockServer,
}

impl Server {
    fn answering(response: ResponseTemplate) -> Self {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let server = runtime.block_on(MockServer::start());
        runtime.block_on(
            Mock::given(method("POST"))
                .and(path("/v1/messages"))
                .and(header("x-api-key", "sk-ant-test"))
                .and(header("anthropic-version", "2023-06-01"))
                .respond_with(response)
                .expect(1)
                .mount(&server),
        );
        Self { runtime, server }
    }

    fn provider(&self) -> AnthropicProvider {
        // The application installs this; a test has to do it itself.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let mut provider = AnthropicProvider::new("sk-ant-test".to_string()).unwrap();
        provider.url = self.server.uri();
        provider
    }

    fn body_sent(&self) -> Value {
        let requests = self
            .runtime
            .block_on(self.server.received_requests())
            .unwrap();
        requests[0].body_json().unwrap()
    }
}

fn message(role: ChatRole, content: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: content.to_string(),
        images: Vec::new(),
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

fn request() -> ChatRequest {
    ChatRequest {
        model: "claude-test".to_string(),
        messages: vec![
            message(ChatRole::System, "Be brief."),
            message(ChatRole::User, "Where is the cube?"),
        ],
        enable_tool_calls: true,
        tools: vec![ToolDefinition {
            name: "find".to_string(),
            description: Some("Finds an object".to_string()),
            parameters_json_schema: json!({"type": "object"}),
        }],
        temperature: None,
        top_p: None,
        max_tokens: None,
    }
}

fn events(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("event: x\ndata: {event}\n\n"))
        .collect()
}

/// Thinking, text with letters of several bytes, and a tool call whose
/// arguments arrive in three pieces.
fn answer() -> Vec<Value> {
    let piece = |partial: &str| {
        json!({"type": "content_block_delta", "index": 2,
               "delta": {"type": "input_json_delta", "partial_json": partial}})
    };
    vec![
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}}),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "thinking_delta", "thinking": "Look."}}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text"}}),
        json!({"type": "content_block_delta", "index": 1,
               "delta": {"type": "text_delta", "text": "Über dort → 箱"}}),
        json!({"type": "content_block_start", "index": 2,
               "content_block": {"type": "tool_use", "id": "t1", "name": "find"}}),
        piece("{\"na"),
        piece("me\": \"cu"),
        piece("be\"}"),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
        json!({"type": "message_stop"}),
    ]
}

/// Hands out one byte at a time: every cut a connection can make.
struct ByteByByte<'a>(&'a [u8]);

impl Read for ByteByByte<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let count = self.0.len().min(out.len()).min(1);
        out[..count].copy_from_slice(&self.0[..count]);
        self.0 = &self.0[count..];
        Ok(count)
    }
}

#[test]
fn the_request_carries_the_key_the_system_text_and_the_tools() {
    let server = Server::answering(ResponseTemplate::new(200).set_body_json(json!({
        "content": [{"type": "text", "text": "Here."}],
        "stop_reason": "end_turn",
    })));
    let response = server.provider().chat(request()).unwrap();
    assert_eq!(response.assistant_message.as_deref(), Some("Here."));
    let body = server.body_sent();
    assert_eq!(body["system"], "Be brief.");
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(body["tools"][0]["name"], "find");
    assert_eq!(body["tools"][0]["input_schema"], json!({"type": "object"}));
}

#[test]
fn a_streamed_answer_is_put_together_from_any_cuts() {
    let body = events(&answer());
    let mut shown = String::new();
    let response = read_stream_response(ByteByByte(body.as_bytes()), &mut |chunk| {
        shown.push_str(&chunk)
    })
    .unwrap();
    assert_eq!(shown, "<think>Look.</think>Über dort → 箱");
    assert_eq!(
        response.assistant_message.as_deref(),
        Some("Über dort → 箱")
    );
    assert_eq!(response.finish_reason.as_deref(), Some("tool_use"));
    assert_eq!(response.tool_calls[0].name, "find");
    assert_eq!(
        response.tool_calls[0].arguments_json,
        json!({"name": "cube"})
    );
}

#[test]
fn an_answer_cut_off_part_way_is_an_error() {
    let server = Server::answering(
        ResponseTemplate::new(200).set_body_raw(events(&answer()[..4]), "text/event-stream"),
    );
    let error = server
        .provider()
        .chat_streaming(request(), &mut |_| {})
        .unwrap_err();
    assert!(error.to_string().contains("before the answer was complete"));
    assert_eq!(server.body_sent()["stream"], true);
}

#[test]
fn refusals_say_what_happened() {
    let refusal = |status, message: &str| {
        ResponseTemplate::new(status).set_body_json(json!({"error": {"message": message}}))
    };
    for (response, expected) in [
        (
            refusal(401, "invalid x-api-key"),
            "401 Unauthorized: invalid x-api-key",
        ),
        (
            refusal(429, "Slow down.").insert_header("retry-after", "7"),
            "(429) during streaming API. Slow down. Retry-After: 7 seconds.",
        ),
        (
            refusal(500, "Overloaded"),
            "500 Internal Server Error: Overloaded",
        ),
    ] {
        let server = Server::answering(response);
        let error = server
            .provider()
            .chat_streaming(request(), &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}
