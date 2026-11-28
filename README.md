# Plugin_AI

The `pulsar.ai` plugin of [Pulsar](https://github.com/Far-Beyond-Pulsar/Pulsar-Native): the language model
providers the editor's agent chat connects to. The chat itself is built into the editor.

| Folder | Provider |
|---|---|
| `providers/anthropic` | Anthropic |
| `providers/aws_bedrock` | AWS Bedrock |
| `providers/demo_random` | Demo (random replies, for testing) |
| `providers/docker_model_runner` | Docker Model Runner |
| `providers/gemini` | Google Gemini |
| `providers/github_copilot` | GitHub Copilot |
| `providers/openai` | OpenAI |
| `providers/opencode` | OpenCode |
| `providers/vertex_ai` | Google Vertex AI |

## Adding a provider

Create `providers/<name>` implementing `agent_chat_core::ProviderCrate`, give it a `provider` function like the
others, and add a line to `build` in `src/lib.rs`.

## Building

It builds inside Pulsar-Native's workspace, where it is vendored at `plugins/vendor/ai`:

```text
cargo build -p ai_plugin --release --features dll
```
