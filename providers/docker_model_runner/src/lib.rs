//! Chat provider for Docker Model Runner's OpenAI-style endpoint on `localhost:12434`
//! (streaming and tool calls). The model can be set with `PULSAR_DOCKER_MODEL`.

use agent_chat_core::{ChatProvider, ChatRequest, ChatResponse, ModelDescriptor};
use agent_openai_wire::{http_client, parse_reply, read_stream, request_payload, Stream};
use anyhow::{anyhow, Context};
use reqwest::blocking::Client;
use serde_json::{json, Value};

const DMR_CHAT_URL: &str = "http://localhost:12434/engines/v1/chat/completions";
const DMR_MODEL_ENV: &str = "PULSAR_DOCKER_MODEL";

/// How the event stream of the runner is read.
const STREAM: Stream = Stream {
    api: "Docker Model Runner",
    reasoning: false,
};

#[cfg(test)]
mod tests;

pub struct DockerModelRunnerProvider {
    client: Client,
    /// The chat endpoint: the tests put a server of their own here.
    chat_url: String,
    models: Vec<ModelDescriptor>,
}

impl DockerModelRunnerProvider {
    pub fn new() -> anyhow::Result<Self> {
        Ok(Self {
            client: http_client()?,
            chat_url: DMR_CHAT_URL.to_string(),
            models: Self::default_models(),
        })
    }

    fn default_models() -> Vec<ModelDescriptor> {
        vec![ModelDescriptor {
            id: "ai/gemma4:4B".to_string(),
            label: "Gemma 4 4B (Docker)".to_string(),
            supports_tools: true,
            context_tokens: 0,
            compact_model: None,
        }]
    }

    fn looks_like_model_id(value: &str) -> bool {
        let value = value.trim();
        !value.is_empty()
            && !value.contains("http://")
            && !value.contains("https://")
            && !value.contains("/engines/v1")
            && !value.contains("/models")
            && !value.contains(' ')
    }

    fn resolve_model(request_model: &str) -> String {
        if let Ok(env_model) = std::env::var(DMR_MODEL_ENV) {
            let env_model = env_model.trim().to_string();
            if Self::looks_like_model_id(&env_model) {
                return env_model;
            }
        }

        request_model.to_string()
    }
}

impl ChatProvider for DockerModelRunnerProvider {
    fn id(&self) -> &str {
        "docker_model_runner"
    }

    fn display_name(&self) -> &str {
        "Docker AI"
    }

    fn models(&self) -> anyhow::Result<Vec<ModelDescriptor>> {
        Ok(self.models.clone())
    }

    fn chat(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let model = Self::resolve_model(&request.model);
        let payload = request_payload(&model, &request);

        let response = self
            .client
            .post(&self.chat_url)
            .header("Content-Type", "application/json")
            .json(&payload)
            .send()
            .context("failed to call Docker Model Runner chat API")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            return Err(anyhow!(
                "Docker Model Runner chat API returned {}: {}",
                status,
                body
            ));
        }

        let raw_response: Value = response
            .json()
            .context("invalid JSON from Docker Model Runner chat API")?;
        Ok(parse_reply(raw_response))
    }

    fn chat_streaming(
        &self,
        request: ChatRequest,
        on_chunk: &mut dyn FnMut(String),
    ) -> anyhow::Result<ChatResponse> {
        let model = Self::resolve_model(&request.model);
        let mut payload = request_payload(&model, &request);
        payload["stream"] = json!(true);

        let response = self
            .client
            .post(&self.chat_url)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .json(&payload)
            .send()
            .context("failed to call Docker Model Runner streaming chat API")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            return Err(anyhow!(
                "Docker Model Runner streaming API returned {}: {}",
                status,
                body
            ));
        }

        read_stream(response, STREAM, on_chunk)
    }
}

use agent_chat_core::{ProviderConfig, ProviderCrate, ProviderEntry, ProviderKind};

pub struct DockerModelRunnerProviderCrate;

impl ProviderCrate for DockerModelRunnerProviderCrate {
    fn entries(&self) -> Vec<ProviderEntry> {
        vec![ProviderEntry {
            id: "docker_model_runner",
            display_name: "Docker Model Runner",
            kind: ProviderKind::Local,
            template: false,
            default_endpoint: Some("http://localhost:12434/engines/v1/chat/completions"),
            config_fields: vec![],
        }]
    }

    fn create(&self, id: &str, _config: ProviderConfig) -> anyhow::Result<Box<dyn ChatProvider>> {
        anyhow::ensure!(id == "docker_model_runner", "unknown provider: {id}");
        Ok(Box::new(DockerModelRunnerProvider::new()?))
    }
}

/// This crate's providers, for the plugin's root to register.
pub fn provider() -> Box<dyn agent_chat_core::ProviderCrate> {
    Box::new(DockerModelRunnerProviderCrate)
}
