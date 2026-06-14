# Fusion Hermes Plugin

A Hermes Agent plugin that adds a `fusion` tool for multi-model deliberation.

## What It Does

Runs your prompt through multiple LLMs in parallel, uses a judge model to
analyze their outputs, and synthesizes the best combined response — all as
a single tool call within Hermes.

## Default Configuration

- **Panel Models:** deepseek-v4-flash-free, mimo-v2.5-free, nemotron-3-ultra-free
- **Judge Model:** mimo-v2.5-free
- **Provider:** OpenCode Zen (free tier)
- **Base URL:** https://opencode.ai/zen/v1
- **API Key:** public

## Installation

```bash
# Copy to Hermes plugins directory
cp -r hermes-plugin/ ~/.hermes/plugins/fusion/

# Enable the plugin
hermes plugins enable fusion

# Start a new session (required for plugin to load)
```

## Usage

Once enabled, the `fusion` tool is available in any Hermes session:

```
# In chat, the model will automatically invoke fusion when it judges
# the task benefits from multiple perspectives.

# Force fusion on any prompt:
fusion(prompt="What are the tradeoffs between microservices and monoliths?")

# Use a preset:
fusion(prompt="Your prompt", preset="budget")

# Custom panel:
fusion(prompt="Your prompt", panel_models=["deepseek-v4-flash-free", "mimo-v2.5-free"])
```

## Presets

| Preset | Panel | Judge |
|--------|-------|-------|
| quality (default) | deepseek-v4-flash-free, mimo-v2.5-free, nemotron-3-ultra-free | mimo-v2.5-free |
| budget | deepseek-v4-flash-free, nemotron-3-ultra-free | deepseek-v4-flash-free |
| deepthink | deepseek-v4-flash-free, mimo-v2.5-free, nemotron-3-ultra-free | mimo-v2.5-free |

## Tool Schema

The `fusion` tool accepts:

- `prompt` (required) — The prompt to send through the fusion pipeline
- `preset` — "quality", "budget", or "deepthink"
- `panel_models` — Override panel models (list of strings)
- `judge_model` — Override the judge/synthesis model
- `temperature` — Temperature for panel models (default: 0.7)
- `max_tokens` — Max tokens per response (default: 4096)

## Architecture

Mirrors OpenRouter's Fusion pipeline:

1. **Panel** — Models answer independently in parallel (asyncio.gather)
2. **Judge** — Analyzes for consensus, contradictions, unique insights, blind spots
3. **Synthesis** — Writes the best combined answer from the analysis
