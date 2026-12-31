use agent_chat_core::{ChatProvider, ChatRequest, ChatResponse, ModelDescriptor};
use agent_openai_wire::{http_client, read_stream, reply, request_payload, Stream};
use anyhow::{anyhow, Context};
use reqwest::blocking::Client;
use serde_json::{json, Value};

const GITHUB_MODELS_CHAT_URL: &str = "https://models.github.ai/inference/chat/completions";
const GITHUB_API_VERSION: &str = "2026-03-10";

/// How the event stream of GitHub Models is read: reasoning is shown too.
const STREAM: Stream = Stream {
    api: "GitHub Models",
    reasoning: true,
};

const GITHUB_MODEL_ENV: &str = "PULSAR_GITHUB_MODEL";

#[cfg(test)]
mod tests;

pub struct GithubCopilotProvider {
    client: Client,
    /// The chat endpoint: the tests put a server of their own here.
    chat_url: String,
    api_key: String,
}

impl GithubCopilotProvider {
    pub fn new(api_key: String) -> anyhow::Result<Self> {
        Ok(Self {
            client: http_client()?,
            chat_url: GITHUB_MODELS_CHAT_URL.to_string(),
            api_key,
        })
    }

    fn resolve_model(request_model: &str) -> String {
        if let Ok(env_model) = std::env::var(GITHUB_MODEL_ENV) {
            let trimmed = env_model.trim().to_string();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
        request_model.to_string()
    }

    /// The OpenAI request; GitHub Models also wants to be told to choose tools.
    fn build_request_payload(model: &str, request: &ChatRequest, stream: bool) -> Value {
        let mut payload = request_payload(model, request);
        if stream {
            payload["stream"] = json!(true);
        }
        if payload.get("tools").is_some() {
            payload["tool_choice"] = json!("auto");
        }
        payload
    }

    fn parse_assistant_message(raw: &Value) -> Option<String> {
        let message = raw
            .get("choices")
            .and_then(|choices| choices.as_array())
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("message"))?;

        let reasoning = message
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());

        let content = message
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());

        match (reasoning, content) {
            (Some(thinking), Some(body)) => Some(format!("<think>{}</think>{}", thinking, body)),
            (Some(thinking), None) => Some(format!("<think>{}</think>", thinking)),
            (None, Some(body)) => Some(body),
            (None, None) => None,
        }
    }

    fn extract_error_message(body: &str) -> Option<String> {
        let parsed: Value = serde_json::from_str(body).ok()?;
        parsed
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(|message| message.as_str())
            .map(|message| message.trim().to_string())
            .filter(|message| !message.is_empty())
    }

    fn format_http_error(response: reqwest::blocking::Response, api_name: &str) -> anyhow::Error {
        let status = response.status();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok())
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        let body = response.text().unwrap_or_default();

        if status.as_u16() == 429 {
            // A body that is not the usual JSON still says what happened.
            let server_message = Self::extract_error_message(&body)
                .or_else(|| Some(body.trim().to_string()).filter(|body| !body.is_empty()))
                .unwrap_or_else(|| "Too many requests to GitHub Models.".to_string());
            let retry_hint = retry_after
                .as_deref()
                .map(|seconds| format!(" Retry-After: {seconds} seconds."))
                .unwrap_or_else(|| " Wait a short time and try again.".to_string());

            return anyhow!(
                "GitHub Models rate limit hit (429) during {api_name}. {server_message}{retry_hint}"
            );
        }

        let body_for_message = if body.trim().is_empty() {
            "<empty body>".to_string()
        } else {
            body
        };

        anyhow!("GitHub Models {api_name} returned {status}: {body_for_message}")
    }
}

impl ChatProvider for GithubCopilotProvider {
    fn id(&self) -> &str {
        "github_copilot"
    }

    fn display_name(&self) -> &str {
        "GitHub Models"
    }

    fn validate_config(&self) -> anyhow::Result<()> {
        if self.api_key.is_empty() {
            return Err(anyhow::anyhow!("GitHub token is required"));
        }
        // Make a lightweight API call to validate the token
        let response = self
            .client
            .get("https://api.github.com/user")
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Accept", "application/vnd.github+json")
            .header("User-Agent", "Pulsar")
            .send()
            .map_err(|e| anyhow::anyhow!("Failed to connect: {e}"))?;

        if response.status().as_u16() == 200 || response.status().as_u16() == 201 {
            Ok(())
        } else if response.status().as_u16() == 401 {
            Err(anyhow::anyhow!("GitHub token is invalid or expired"))
        } else if response.status().as_u16() == 403 {
            Err(anyhow::anyhow!(
                "GitHub token lacks permission or is rate-limited"
            ))
        } else {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            Err(anyhow::anyhow!("GitHub API returned {status}: {body}"))
        }
    }

    fn models(&self) -> anyhow::Result<Vec<ModelDescriptor>> {
        let url = "https://models.github.ai/catalog/models";
        let response = self
            .client
            .get(url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Accept", "application/json")
            .header("X-GitHub-Api-Version", "2026-03-10")
            .send()
            .map_err(|e| anyhow::anyhow!("Failed to fetch GitHub Models: {e}"))?;
        if !response.status().is_success() {
            return Err(anyhow::anyhow!(
                "GitHub Models catalog API {}: {}",
                response.status(),
                response.text().unwrap_or_default()
            ));
        }
        let body: serde_json::Value = response.json()?;
        let models = body
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?.to_string();
                        let label = m
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&id)
                            .to_string();
                        let supports_tools = m
                            .get("capabilities")
                            .and_then(|c| c.as_array())
                            .map(|caps| caps.iter().any(|c| c.as_str() == Some("function_calling")))
                            .unwrap_or(false);
                        let context_tokens = m
                            .get("limits")
                            .and_then(|l| l.get("max_input_tokens"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32;
                        Some(ModelDescriptor {
                            id,
                            label,
                            supports_tools,
                            context_tokens,
                            compact_model: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(models)
    }

    fn chat(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let model = Self::resolve_model(&request.model);
        let payload = Self::build_request_payload(&model, &request, false);

        let response = self
            .client
            .post(&self.chat_url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", GITHUB_API_VERSION)
            .json(&payload)
            .send()
            .context("failed to call GitHub Models chat API")?;

        if !response.status().is_success() {
            return Err(Self::format_http_error(response, "chat API"));
        }

        let raw_response: Value = response
            .json()
            .context("invalid JSON from GitHub Models API")?;

        let message = Self::parse_assistant_message(&raw_response);
        Ok(reply(raw_response, message))
    }

    fn chat_streaming(
        &self,
        request: ChatRequest,
        on_chunk: &mut dyn FnMut(String),
    ) -> anyhow::Result<ChatResponse> {
        let model = Self::resolve_model(&request.model);

        tracing::debug!(
            "[agent_provider_github_copilot] starting streaming request model={}",
            model
        );

        let payload = Self::build_request_payload(&model, &request, true);

        let response = self
            .client
            .post(&self.chat_url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .header("X-GitHub-Api-Version", GITHUB_API_VERSION)
            .json(&payload)
            .send()
            .context("failed to call GitHub Models streaming chat API")?;

        if !response.status().is_success() {
            tracing::error!(
                "[agent_provider_github_copilot] streaming request failed status={}",
                response.status()
            );
            return Err(Self::format_http_error(response, "streaming API"));
        }

        read_stream(response, STREAM, on_chunk)
    }
}

use agent_chat_core::{ConfigField, ProviderConfig, ProviderCrate, ProviderEntry, ProviderKind};

pub struct GithubCopilotProviderCrate;

impl ProviderCrate for GithubCopilotProviderCrate {
    fn entries(&self) -> Vec<ProviderEntry> {
        vec![ProviderEntry {
            id: "github_copilot",
            display_name: "GitHub Copilot",
            kind: ProviderKind::Cloud,
            template: false,
            default_endpoint: Some("https://models.github.ai/inference/chat/completions"),
            config_fields: vec![ConfigField {
                key: "token",
                label: "GitHub Token",
                description: "GitHub personal access token with Copilot access",
                sensitive: true,
                required: true,
                placeholder: Some("ghp_..."),
            }],
        }]
    }

    fn create(&self, id: &str, config: ProviderConfig) -> anyhow::Result<Box<dyn ChatProvider>> {
        anyhow::ensure!(id == "github_copilot", "unknown provider: {id}");
        let token = config.get("token").unwrap_or_default().to_string();
        Ok(Box::new(GithubCopilotProvider::new(token)?))
    }
}

/// This crate's providers, for the plugin's root to register.
pub fn provider() -> Box<dyn agent_chat_core::ProviderCrate> {
    Box::new(GithubCopilotProviderCrate)
}
