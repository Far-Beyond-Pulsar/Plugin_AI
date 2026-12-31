//! Chat providers for OpenAI-compatible and Ollama servers.

mod chat_provider;
mod entries;
#[cfg(test)]
mod http_tests;
mod ollama_wire;
mod openai_wire;
mod provider_crate;
mod roles;
mod transport;
mod urls;

#[cfg(test)]
mod template_tests;

pub use provider_crate::OpenAiProviderCrate;

/// This crate's providers, for the plugin's root to register.
pub fn provider() -> Box<dyn agent_chat_core::ProviderCrate> {
    Box::new(OpenAiProviderCrate)
}
