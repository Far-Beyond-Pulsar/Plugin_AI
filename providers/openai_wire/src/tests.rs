use agent_chat_core::{ChatMessage, ChatRequest, ChatRole};
use serde_json::json;

use super::{parse_reply, read_stream, request_payload, Stream};

fn read(events: &str, reasoning: bool) -> (agent_chat_core::ChatResponse, String) {
    let mut shown = String::new();
    let stream = Stream {
        api: "test API",
        reasoning,
    };
    let response = read_stream(events.as_bytes(), stream, &mut |chunk| {
        shown.push_str(&chunk)
    })
    .expect("a complete stream");
    (response, shown)
}

#[test]
fn a_streamed_tool_call_is_put_together_from_its_parts() {
    let events = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",",
        "\"function\":{\"name\":\"move\",\"arguments\":\"{\\\"x\\\":\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,",
        "\"function\":{\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
    );
    let (response, _) = read(events, false);
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "move");
    assert_eq!(response.tool_calls[0].arguments_json, json!({ "x": 1 }));
}

#[test]
fn reasoning_is_shown_only_when_asked_for_and_is_no_part_of_the_answer() {
    let events = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"yes\"},\"finish_reason\":\"stop\"}]}\n\n",
    );
    let (response, shown) = read(events, true);
    assert_eq!(shown, "<think>hm</think>yes");
    assert_eq!(response.assistant_message.as_deref(), Some("yes"));
    assert_eq!(read(events, false).1, "yes");
}

#[test]
fn the_payload_carries_the_model_it_is_given() {
    let request = ChatRequest {
        model: "asked".to_string(),
        messages: vec![ChatMessage {
            role: ChatRole::AgentEvent,
            content: "done".to_string(),
            images: Vec::new(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }],
        tools: Vec::new(),
        temperature: None,
        top_p: None,
        max_tokens: None,
        enable_tool_calls: true,
    };
    let payload = request_payload("used", &request);
    assert_eq!(payload["model"], "used");
    assert_eq!(payload["messages"][0]["role"], "system");
    assert!(payload.get("tools").is_none());
    assert!(payload.get("stream").is_none());
}

#[test]
fn a_whole_reply_keeps_its_finish_reason() {
    let response = parse_reply(json!({
        "choices": [{ "message": { "content": "ok" }, "finish_reason": "stop" }]
    }));
    assert_eq!(response.assistant_message.as_deref(), Some("ok"));
    assert_eq!(response.finish_reason.as_deref(), Some("stop"));
    assert_eq!(response.streamed_text_chunks, vec!["ok".to_string()]);
}
