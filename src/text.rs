//! The providers' configuration labels and descriptions in the current
//! language.
//!
//! A provider states them in English as `&'static str`
//! (`agent_chat_core::ConfigField`), and its entries are kept for the life of
//! the chat panel; [`translate`] is the lookup the chat uses where it shows
//! them, so they follow the language.

use rust_i18n::t;

/// `(the English text, its translation key)`.
const TEXTS: &[(&str, &str)] = &[
    ("API Key", "AiProvider.Label.ApiKey"),
    ("Endpoint URL", "AiProvider.Label.Endpoint"),
    ("GitHub Token", "AiProvider.Label.GitHubToken"),
    ("AWS Configuration", "AiProvider.Label.Aws"),
    ("Google Cloud Configuration", "AiProvider.Label.Google"),
    (
        "Your Anthropic API key (sk-ant-...)",
        "AiProvider.Text.AnthropicKey",
    ),
    ("Your Google AI Studio API key", "AiProvider.Text.GeminiKey"),
    (
        "GitHub personal access token with Copilot access",
        "AiProvider.Text.CopilotToken",
    ),
    (
        "AWS Bedrock uses standard AWS credential chain (env vars, ~/.aws, IAM roles)",
        "AiProvider.Text.Bedrock",
    ),
    (
        "Vertex AI uses standard GCP credential chain (gcloud auth, GOOGLE_APPLICATION_CREDENTIALS)",
        "AiProvider.Text.Vertex",
    ),
    (
        "Optional. Leave empty if the server doesn't require one",
        "AiProvider.Text.OptionalKey",
    ),
    ("Ollama server URL", "AiProvider.Text.OllamaUrl"),
    ("API base URL", "AiProvider.Text.BaseUrl"),
];

/// The translation of a text that names something, `None` when `english` is
/// not one of those.
fn named(english: &str) -> Option<String> {
    if let Some(url) = english.strip_prefix("Server URL. Leave empty for ") {
        return Some(t!("AiProvider.Text.ServerUrlDefault", url = url).into_owned());
    }
    if let Some(name) = english
        .strip_prefix("Your ")
        .and_then(|rest| rest.strip_suffix(" API key (get it at https://opencode.ai/auth)"))
    {
        return Some(t!("AiProvider.Text.OpenCodeKey", name = name).into_owned());
    }
    english
        .strip_suffix(" API key")
        .map(|name| t!("AiProvider.Text.NamedKey", name = name).into_owned())
}

pub(crate) fn translate(english: &str) -> Option<String> {
    match TEXTS.iter().find(|(text, _)| *text == english) {
        Some((_, key)) => Some(t!(*key).into_owned()),
        None => named(english),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_text_is_in_the_english_file() {
        for (english, key) in TEXTS {
            assert_eq!(t!(*key, locale = "en"), *english, "{key}");
        }
    }

    #[test]
    fn texts_that_name_something_keep_the_name() {
        for english in [
            "Server URL. Leave empty for http://localhost:1234/v1",
            "Your Zen API key (get it at https://opencode.ai/auth)",
            "Groq API key",
        ] {
            assert_eq!(translate(english).as_deref(), Some(english));
        }
    }
}
