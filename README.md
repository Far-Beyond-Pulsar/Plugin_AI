# AI Providers

Connect the Pulsar editor's agent chat to a language model. This plugin adds the providers: OpenAI and compatible services (including local Ollama, LM Studio, llama.cpp and vLLM), OpenCode, Anthropic, Google Gemini, GitHub and Docker Model Runner. The chat itself is built into the editor.

## Getting started

1. Open your project in the Pulsar editor.
2. Open the agent chat and pick a provider.
3. Enter what the provider asks for, such as an API key or an endpoint address, then choose a model.

## What you need

- [Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native). The plugin comes with its source (`plugins/vendor/ai`), so there is nothing else to download. It is on by default. To turn it off for a project, add `"pulsar.ai" = false` under `[plugins]` in the project's `Pulsar.toml`.
- An account and API key for Anthropic, Gemini, OpenCode or OpenAI. The GitHub provider takes a personal access token.
- Or a model server on your own machine: Ollama, LM Studio, llama.cpp, vLLM or Docker Model Runner.

## For developers

Pulsar-Native vendors this repository as a git submodule at `plugins/vendor/ai`. It builds only inside a Pulsar-Native checkout.

| Folder | Provider |
|---|---|
| `providers/anthropic` | Anthropic |
| `providers/demo_random` | Demo (random replies, for testing) |
| `providers/docker_model_runner` | Docker Model Runner |
| `providers/gemini` | Google Gemini |
| `providers/github_copilot` | GitHub Copilot (calls GitHub Models) |
| `providers/openai` | OpenAI |
| `providers/opencode` | OpenCode |

### Adding a provider

Create `providers/<name>` implementing `agent_chat_core::ProviderCrate`, give it a `provider` function like the
others, and add a line to `build` in `src/lib.rs`.

### Building

It builds inside Pulsar-Native's workspace, where it is vendored at `plugins/vendor/ai`:

```text
cargo build -p ai_plugin --release --features dll
```
