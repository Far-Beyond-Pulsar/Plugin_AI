//! The `pulsar.ai` plugin: the language model providers the agent chat
//! connects to. The chat is built into the editor and names no provider; it
//! lists what plugins register (`agent_chat_core::AgentProviderRegistration`).
//!
//! Each provider is a crate under `providers/`. This root is the one place
//! they are registered: to add one, add its crate, give it a `provider`
//! function and one line in [`build`].

use agent_chat_core::{AgentProviderRegistration, ProviderCrate};

rust_i18n::i18n!("locales", fallback = "en");

mod text;

pulsar_plugins::installed!("pulsar-plugin.toml", build);

pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The providers state their configuration text in English; the chat
    // translates it where shown (`text`).
    p.add(pulsar_plugins::Translations {
        origin: p.origin(),
        translate: text::translate,
    });
    // Id and place in the chat's list.
    offer(p, "agent.openai", 0, agent_provider_openai::provider);
    offer(p, "agent.opencode", 10, agent_provider_opencode::provider);
    offer(p, "agent.anthropic", 20, agent_provider_anthropic::provider);
    offer(p, "agent.gemini", 30, agent_provider_gemini::provider);
    offer(
        p,
        "agent.github_copilot",
        40,
        agent_provider_github_copilot::provider,
    );
    offer(
        p,
        "agent.aws_bedrock",
        50,
        agent_provider_aws_bedrock::provider,
    );
    offer(p, "agent.vertex_ai", 60, agent_provider_vertex_ai::provider);
    offer(
        p,
        "agent.demo_random",
        70,
        agent_provider_demo_random::provider,
    );
    offer(
        p,
        "agent.docker_model_runner",
        80,
        agent_provider_docker_model_runner::provider,
    );
}

fn offer(
    p: &mut pulsar_plugins::PluginBuilder,
    id: &'static str,
    order: i32,
    create: fn() -> Box<dyn ProviderCrate>,
) {
    p.add(AgentProviderRegistration {
        origin: p.origin(),
        id,
        order,
        create,
    });
}

#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
