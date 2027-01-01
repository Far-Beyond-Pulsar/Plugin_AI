//! The provider against a server of our own, and its stream readers against
//! every cut a connection can make.

use std::io::Read;

use agent_chat_core::{ChatMessage, ChatProvider, ChatRequest, ChatRole, ToolDefinition};
use serde_json::{json, Value};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::chat_provider::OpenAiChatProvider;
use crate::chat_provider::STREAM;
use crate::ollama_wire::read_ollama_stream;
use agent_openai_wire::read_stream;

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
                .and(path("/v1/chat/completions"))
                .and(header("Authorization", "Bearer key"))
                .respond_with(response)
                .expect(1)
                .mount(&server),
        );
        Self { runtime, server }
    }

    fn provider(&self) -> OpenAiChatProvider {
        // The application installs this; a test has to do it itself.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        OpenAiChatProvider {
            client: reqwest::blocking::Client::new(),
            id: "openai".to_string(),
            display_name: "OpenAI".to_string(),
            chat_url: format!("{}/v1/chat/completions", self.server.uri()),
            models_url: format!("{}/v1/models", self.server.uri()),
            api_key: "key".to_string(),
            is_ollama: false,
            cloud: true,
        }
    }

    fn body_sent(&self) -> Value {
        let requests = self
            .runtime
            .block_on(self.server.received_requests())
            .unwrap();
        requests[0].body_json().unwrap()
    }
}

fn request() -> ChatRequest {
    ChatRequest {
        model: "model".to_string(),
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: "Where is the cube?".to_string(),
            images: Vec::new(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }],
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
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

/// Text with letters of several bytes, and a tool call whose arguments arrive
/// in three pieces.
fn answer() -> Vec<Value> {
    let delta = |delta: Value| json!({"choices": [{"delta": delta}]});
    let piece = |arguments: &str| {
        delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}))
    };
    vec![
        delta(json!({"content": "Über dort → 箱"})),
        delta(json!({"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "find"}}]})),
        piece("{\"na"),
        piece("me\": \"cu"),
        piece("be\"}"),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
    ]
}

/// Hands out one byte at a time.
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
fn a_streamed_answer_is_put_together_from_any_cuts() {
    let body = events(&answer());
    let response = read_stream(ByteByByte(body.as_bytes()), STREAM, &mut |_| {}).unwrap();
    assert_eq!(
        response.assistant_message.as_deref(),
        Some("Über dort → 箱")
    );
    assert_eq!(response.tool_calls[0].name, "find");
    assert_eq!(
        response.tool_calls[0].arguments_json,
        json!({"name": "cube"})
    );

    // Some servers end with `[DONE]` and give no reason.
    let body = events(&answer()[..1]) + "data: [DONE]\n\n";
    assert!(read_stream(body.as_bytes(), STREAM, &mut |_| {}).is_ok());
}

#[test]
fn an_answer_cut_off_part_way_is_an_error() {
    let server = Server::answering(
        ResponseTemplate::new(200).set_body_raw(events(&answer()[..2]), "text/event-stream"),
    );
    let error = server
        .provider()
        .chat_streaming(request(), &mut |_| {})
        .unwrap_err();
    assert!(error.to_string().contains("before the answer was complete"));
    let body = server.body_sent();
    assert_eq!(body["stream"], true);
    assert_eq!(body["tools"][0]["function"]["name"], "find");

    let part = json!({"message": {"content": "Half"}, "done": false}).to_string();
    assert!(read_ollama_stream(part.as_bytes(), &mut |_| {}).is_err());
    let whole = format!("{part}\n{}", json!({"done": true, "done_reason": "stop"}));
    assert!(read_ollama_stream(whole.as_bytes(), &mut |_| {}).is_ok());
}

#[test]
fn refusals_say_what_happened() {
    for (status, message) in [(401, "bad key"), (429, "slow down"), (500, "overloaded")] {
        let mut response = ResponseTemplate::new(status).set_body_string(message);
        if status == 429 {
            response = response.insert_header("retry-after", "7");
        }
        let server = Server::answering(response);
        let error = server
            .provider()
            .chat_streaming(request(), &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(error.contains(&status.to_string()), "{error}");
        assert!(error.contains(message), "{error}");
        assert_eq!(error.contains("(Retry-After: 7)"), status == 429, "{error}");
    }
}
