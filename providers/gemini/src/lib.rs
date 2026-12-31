//! Chat provider for Google Gemini through its OpenAI-compatible endpoint (streaming).

use agent_chat_core::{ChatMessage, ChatProvider, ChatRequest, ChatResponse, ModelDescriptor};
use agent_openai_wire::{http_client, map_role, parse_reply, read_stream, Stream};
use anyhow::{anyhow, Context};
use reqwest::blocking::Client;
use serde_json::{json, Value};

const GEMINI_CHAT_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai/";

/// How the event stream of the Gemini endpoint is read.
const STREAM: Stream = Stream {
    api: "Gemini",
    reasoning: false,
};

#[cfg(test)]
mod tests;

pub struct GeminiProvider {
    client: Client,
    /// Where the API is, ending in `/`: the tests put a server of their own here.
    url: String,
    api_key: String,
}

impl GeminiProvider {
    pub fn new(api_key: String) -> anyhow::Result<Self> {
        Ok(Self {
            client: http_client()?,
            url: GEMINI_CHAT_URL.to_string(),
            api_key,
        })
    }
}

impl ChatProvider for GeminiProvider {
    fn id(&self) -> &str {
        "gemini"
    }

    fn display_name(&self) -> &str {
        "Google Gemini"
    }

    fn validate_config(&self) -> anyhow::Result<()> {
        if self.api_key.is_empty() {
            return Err(anyhow::anyhow!("Gemini API key is required"));
        }
        let url = format!("{}models", self.url);
        let response = self
            .client
            .get(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .send()
            .map_err(|e| anyhow::anyhow!("Failed to connect to Gemini: {e}"))?;
        if response.status().is_success() {
            Ok(())
        } else if response.status().as_u16() == 401 || response.status().as_u16() == 403 {
            Err(anyhow::anyhow!("Gemini API key is invalid or expired"))
        } else {
            Err(anyhow::anyhow!(
                "Gemini API returned {}: {}",
                response.status(),
                response.text().unwrap_or_default()
            ))
        }
    }

    fn models(&self) -> anyhow::Result<Vec<ModelDescriptor>> {
        let url = format!("{}models", self.url);
        let response = self
            .client
            .get(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .send()
            .map_err(|e| anyhow::anyhow!("Failed to fetch Gemini models: {e}"))?;
        if !response.status().is_success() {
            return Err(anyhow::anyhow!(
                "Gemini models API {}: {}",
                response.status(),
                response.text().unwrap_or_default()
            ));
        }
        let body: serde_json::Value = response.json()?;
        let models = body
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?.to_string();
                        let label = m
                            .get("display_name")
                            .or_else(|| m.get("name"))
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
                    .collect()
            })
            .unwrap_or_default();
        Ok(models)
    }

    fn chat(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let messages: Vec<Value> = request
            .messages
            .iter()
            .map(|message: &ChatMessage| {
                json!({
                    "role": map_role(message.role),
                    "content": message.openai_content(),
                })
            })
            .collect();

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
        });

        if let Some(temperature) = request.temperature {
            payload["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.top_p {
            payload["top_p"] = json!(top_p);
        }
        if let Some(max_tokens) = request.max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }

        // The key goes in a header, as for `models`: never in the URL, which
        // proxies and logs record.
        let url = format!("{}chat/completions", self.url);
        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&payload)
            .send()
            .context("failed to call Gemini chat API")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            return Err(anyhow!("Gemini API returned {}: {}", status, body));
        }

        let raw_response: Value = response.json().context("invalid JSON from Gemini API")?;
        // No tools are sent, so the reply has no tool calls to read.
        Ok(parse_reply(raw_response))
    }

    fn chat_streaming(
        &self,
        request: ChatRequest,
        on_chunk: &mut dyn FnMut(String),
    ) -> anyhow::Result<ChatResponse> {
        let messages: Vec<Value> = request
            .messages
            .iter()
            .map(|message: &ChatMessage| {
                json!({
                    "role": map_role(message.role),
                    "content": message.openai_content(),
                })
            })
            .collect();

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "stream": true,
        });

        if let Some(temperature) = request.temperature {
            payload["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.top_p {
            payload["top_p"] = json!(top_p);
        }
        if let Some(max_tokens) = request.max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }

        let url = format!("{}chat/completions", self.url);
        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .json(&payload)
            .send()
            .context("failed to call Gemini streaming chat API")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            return Err(anyhow!(
                "Gemini streaming API returned {}: {}",
                status,
                body
            ));
        }

        read_stream(response, STREAM, on_chunk)
    }
}

use agent_chat_core::{ConfigField, ProviderConfig, ProviderCrate, ProviderEntry, ProviderKind};

pub struct GeminiProviderCrate;

impl ProviderCrate for GeminiProviderCrate {
    fn entries(&self) -> Vec<ProviderEntry> {
        vec![ProviderEntry {
            id: "gemini",
            display_name: "Gemini",
            kind: ProviderKind::Cloud,
            template: false,
            default_endpoint: Some("https://generativelanguage.googleapis.com/v1beta/openai/"),
            config_fields: vec![ConfigField {
                key: "api_key",
                label: "API Key",
                description: "Your Google AI Studio API key",
                sensitive: true,
                required: true,
                placeholder: Some("AIza..."),
            }],
        }]
    }

    fn create(&self, id: &str, config: ProviderConfig) -> anyhow::Result<Box<dyn ChatProvider>> {
        anyhow::ensure!(id == "gemini", "unknown provider: {id}");
        let api_key = config.get("api_key").unwrap_or_default().to_string();
        Ok(Box::new(GeminiProvider::new(api_key)?))
    }
}

/// This crate's providers, for the plugin's root to register.
pub fn provider() -> Box<dyn agent_chat_core::ProviderCrate> {
    Box::new(GeminiProviderCrate)
}
