//! Chat provider for the OpenCode endpoints (`opencode.ai/go` and `opencode.ai/zen`),
//! OpenAI-style with streaming and tool calls.

use agent_chat_core::{
    ChatProvider, ChatRequest, ChatResponse, ConfigField, ModelDescriptor, ProviderConfig,
    ProviderCrate, ProviderEntry, ProviderKind,
};
use agent_openai_wire::{http_client, parse_reply, read_stream, request_payload, Stream};
use anyhow::{anyhow, Context};
use reqwest::blocking::Client;
use serde_json::{json, Value};

fn models_url(base: &str) -> String {
    format!("{}/models", base.trim_end_matches('/'))
}

#[cfg(test)]
mod tests;

struct Entry {
    id: &'static str,
    display_name: &'static str,
    endpoint: &'static str, // base URL without path
}

const ENTRIES: &[Entry] = &[
    Entry {
        id: "opencode_go",
        display_name: "OpenCode Go",
        endpoint: "https://opencode.ai/go/v1",
    },
    Entry {
        id: "opencode_zen",
        display_name: "OpenCode Zen",
        endpoint: "https://opencode.ai/zen/v1",
    },
];

/// All models use /chat/completions — OpenCode Zen's universal endpoint.
/// (The /responses and /messages endpoints are documented per-model but
/// /chat/completions handles the upstream conversion.)
fn endpoint_for_model(base: &str, _model: &str) -> String {
    format!("{}/chat/completions", base.trim_end_matches('/'))
}

pub struct OpenCodeProviderCrate;

impl ProviderCrate for OpenCodeProviderCrate {
    fn entries(&self) -> Vec<ProviderEntry> {
        ENTRIES
            .iter()
            .map(|e| ProviderEntry {
                id: e.id,
                display_name: e.display_name,
                kind: ProviderKind::Cloud,
                template: false,
                default_endpoint: Some(e.endpoint),
                config_fields: vec![ConfigField {
                    key: "api_key",
                    label: "API Key",
                    description: format!(
                        "Your {} API key (get it at https://opencode.ai/auth)",
                        e.display_name
                    )
                    .leak(),
                    sensitive: true,
                    required: true,
                    placeholder: None,
                }],
            })
            .collect()
    }

    fn create(&self, id: &str, config: ProviderConfig) -> anyhow::Result<Box<dyn ChatProvider>> {
        let entry = ENTRIES
            .iter()
            .find(|e| e.id == id)
            .ok_or_else(|| anyhow!("unknown provider: {id}"))?;
        let api_key = config.get("api_key").unwrap_or_default().to_string();
        Ok(Box::new(OpenCodeChatProvider {
            client: http_client()?,
            id: id.to_string(),
            display_name: entry.display_name.to_string(),
            base_endpoint: entry.endpoint.to_string(),
            api_key,
        }))
    }
}

struct OpenCodeChatProvider {
    client: Client,
    id: String,
    display_name: String,
    base_endpoint: String,
    api_key: String,
}

impl ChatProvider for OpenCodeChatProvider {
    fn id(&self) -> &str {
        &self.id
    }
    fn display_name(&self) -> &str {
        &self.display_name
    }

    fn validate_config(&self) -> anyhow::Result<()> {
        if self.api_key.is_empty() {
            return Err(anyhow::anyhow!("API key is required"));
        }
        let murl = models_url(&self.base_endpoint);
        let mut req = self
            .client
            .get(&murl)
            .header("Content-Type", "application/json");
        req = req.header("Authorization", format!("Bearer {}", self.api_key));
        match req.send() {
            Ok(resp) => match resp.status().as_u16() {
                401 | 403 => Err(anyhow::anyhow!("API key is invalid or expired")),
                _ => Ok(()),
            },
            // A hosted API: unreachable means misconfigured, not merely down.
            Err(e) => Err(anyhow!("could not reach {murl}: {e}")),
        }
    }

    fn models(&self) -> anyhow::Result<Vec<ModelDescriptor>> {
        let murl = models_url(&self.base_endpoint);
        let mut req = self
            .client
            .get(&murl)
            .header("Content-Type", "application/json");
        if !self.api_key.is_empty() {
            req = req.header("Authorization", format!("Bearer {}", self.api_key));
        }
        let resp = match req.send() {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(error = %e, "models fetch failed");
                return Ok(vec![]);
            }
        };
        if !resp.status().is_success() {
            tracing::warn!(status = %resp.status(), "models API error");
            return Ok(vec![]);
        }
        let text = match resp.text() {
            Ok(t) => t,
            Err(_) => return Ok(vec![]),
        };
        let body: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, response = %text, "models JSON parse failed");
                return Ok(vec![]);
            }
        };
        let arr: Vec<Value> = match body {
            Value::Array(ref a) => a.clone(),
            Value::Object(_) => body
                .get("data")
                .and_then(|d| d.as_array())
                .cloned()
                .unwrap_or_default(),
            _ => vec![],
        };
        Ok(arr
            .iter()
            .filter_map(|m| {
                let id = m.get("id")?.as_str()?.to_string();
                let label = m
                    .get("name")
                    .or_else(|| m.get("id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(&id)
                    .to_string();
                Some(ModelDescriptor {
                    id,
                    label,
                    supports_tools: true,
                    context_tokens: 0,
                    compact_model: None,
                })
            })
            .collect())
    }

    fn chat(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let url = endpoint_for_model(&self.base_endpoint, &request.model);
        let payload = payload(&request, false);
        let body = self.send(&url, &payload)?;
        Ok(parse_reply(body))
    }

    fn chat_streaming(
        &self,
        request: ChatRequest,
        on_chunk: &mut dyn FnMut(String),
    ) -> anyhow::Result<ChatResponse> {
        let url = endpoint_for_model(&self.base_endpoint, &request.model);
        let payload = payload(&request, true);
        let mut req = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .json(&payload);
        if !self.api_key.is_empty() {
            req = req.header("Authorization", format!("Bearer {}", self.api_key));
        }
        let response = req.send().with_context(|| format!("chat {}", url))?;
        if !response.status().is_success() {
            return Err(anyhow!(
                "chat API {}: {}",
                response.status(),
                response.text().unwrap_or_default()
            ));
        }
        read_stream(response, STREAM, on_chunk)
    }
}

impl OpenCodeChatProvider {
    fn send(&self, url: &str, payload: &Value) -> anyhow::Result<Value> {
        let mut req = self
            .client
            .post(url)
            .header("Content-Type", "application/json")
            .json(payload);
        if !self.api_key.is_empty() {
            req = req.header("Authorization", format!("Bearer {}", self.api_key));
        }
        let resp = req.send().with_context(|| format!("chat {}", url))?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "chat API {}: {}",
                resp.status(),
                resp.text().unwrap_or_default()
            ));
        }
        Ok(resp.json()?)
    }
}

/// How the event stream of these endpoints is read.
const STREAM: Stream = Stream {
    api: "chat API",
    reasoning: false,
};

/// The OpenAI request, without the sampling settings: OpenCode takes its own.
fn payload(request: &ChatRequest, stream: bool) -> Value {
    let mut payload = request_payload(&request.model, request);
    if let Some(fields) = payload.as_object_mut() {
        fields.remove("temperature");
        fields.remove("top_p");
    }
    payload["stream"] = json!(stream);
    payload
}

/// This crate's providers, for the plugin's root to register.
pub fn provider() -> Box<dyn agent_chat_core::ProviderCrate> {
    Box::new(OpenCodeProviderCrate)
}
