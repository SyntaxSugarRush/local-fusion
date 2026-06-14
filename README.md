# Local Fusion

A local, self-hosted implementation of OpenRouter's Fusion feature — a multi-model
deliberation engine that runs your prompt through multiple LLMs in parallel, analyzes
their outputs with a judge model, and synthesizes the best combined response.

**Inspired by:** [OpenRouter Fusion](https://openrouter.ai/fusion)
**Docs:** [OpenRouter Fusion Documentation](https://openrouter.ai/docs/guides/features/server-tools/fusion)

## How It Works

```
Your Prompt
    │
    ▼
┌─────────────────────────────────────────────┐
│  PANEL (parallel)                           │
│  Model A ──→ Response A                     │
│  Model B ──→ Response B                     │
│  Model C ──→ Response C                     │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  JUDGE                                      │
│  Analyze: consensus, contradictions,        │
│  unique insights, blind spots               │
│  → Structured JSON analysis                 │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  SYNTHESIS                                  │
│  Write the best possible answer from        │
│  the analysis                               │
└─────────────────────────────────────────────┘
    │
    ▼
Final Answer
```

## Requirements

```bash
pip install httpx rich
```

## Quick Start

```bash
# Set your API key
export OPENAI_API_KEY="sk-..."       # OpenRouter key
# or
export OPENAI_API_KEY="ollama"       # Ollama (any value works)

# Basic usage
python fusion.py "What are the strongest arguments for and against a carbon tax?"

# Use a preset
python fusion.py --preset budget "Compare ridge, lasso, and elastic-net regression"

# Custom panel
python fusion.py --panel gpt-4o llama3:70b mistral --judge gpt-4o "Explain transformers"

# Local Ollama
python fusion.py \
  --base-url http://localhost:11434/v1 \
  --api-key ollama \
  --panel llama3:70b mistral codellama:34b \
  --judge llama3:70b \
  "What are the tradeoffs between microservices and monoliths?"

# Read prompt from stdin
echo "Explain quantum entanglement" | python fusion.py --stdin

# Save full JSON result
python fusion.py --save result.json "Your prompt"

# JSON output only
python fusion.py --json "Your prompt" | jq .synthesis

# Panel-only mode (no synthesis, just analysis)
python fusion.py --no-synthesize --verbose "Your prompt"
```

## Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for your LLM provider |
| `OPENAI_BASE_URL` | Base URL for the API (default: `https://openrouter.ai/api`) |

### CLI Arguments

```
python fusion.py [OPTIONS] PROMPT

Positional:
  PROMPT                   The prompt to fuse

Options:
  --stdin                  Read prompt from stdin
  --preset NAME            Use a preset: quality, budget, deepthink
  --panel MODEL [MODEL...] Panel models (space-separated)
  --judge MODEL            Judge/synthesis model
  --config FILE            JSON config file
  --base-url URL           API base URL (default: OpenRouter)
  --api-key KEY            API key
  --temperature FLOAT      Panel model temperature (default: 0.7)
  --max-tokens INT         Max tokens per response (default: 4096)
  --timeout FLOAT          Timeout in seconds (default: 120)
  --verbose, -v            Show detailed analysis
  --json                   Output full result as JSON
  --save FILE              Save JSON result to file
  --no-synthesize          Skip synthesis, only panel + judge
  --list-presets           List available presets
```

### Presets

| Preset | Panel Models | Judge | Best For |
|--------|-------------|-------|----------|
| `quality` | Claude Sonnet 4, GPT-4o, Gemini 2.5 Pro | GPT-4o | High-quality results |
| `budget` | GPT-4o-mini, Gemini 2.0 Flash, Llama 4 Maverick | GPT-4o-mini | Cost-effective |
| `deepthink` | Claude Sonnet 4, GPT-4o, Gemini 2.5 Pro, DeepSeek, Llama 4 | Claude Sonnet 4 | Deep analysis |

### Config File Format

```json
{
  "panel": [
    "anthropic/claude-sonnet-4-20250514",
    "openai/gpt-4o",
    "google/gemini-2.5-pro-preview-05-06"
  ],
  "judge": "openai/gpt-4o"
}
```

## Supported Providers

Any OpenAI-compatible API works:

| Provider | Base URL | Notes |
|----------|----------|-------|
| OpenRouter | `https://openrouter.ai/api` | 400+ models |
| Ollama | `http://localhost:11434/v1` | Local models |
| vLLM | `http://localhost:8000/v1` | Local inference |
| llama.cpp | `http://localhost:8080/v1` | Local GGUF |
| LM Studio | `http://localhost:1234/v1` | Local GUI |
| Together AI | `https://api.together.xyz/v1` | Cloud |
| Groq | `https://api.groq.com/openai/v1` | Fast inference |

## Architecture

This tool mirrors OpenRouter's Fusion pipeline:

1. **Panel Phase** — All models receive the same prompt simultaneously via
   `asyncio.gather()`. Each runs independently with no cross-talk.

2. **Judge Phase** — A designated model receives all panel outputs and produces
   structured JSON analysis identifying consensus, contradictions, unique
   insights, and blind spots.

3. **Synthesis Phase** — The judge model (or a separate outer model) reads
   the structured analysis and writes the final answer.

The key insight from OpenRouter's research: the synthesis step itself provides
significant lift (6.7 points on DRACO benchmark), even when fusing a model
with itself.

## Output

### Default (Rich terminal)
Pretty-printed with tables, panels, and markdown rendering.

### JSON mode (`--json`)
```json
{
  "panel_responses": [
    {"model": "gpt-4o", "content": "...", "latency_ms": 1234, "tokens": 567}
  ],
  "analysis": {
    "consensus": ["..."],
    "contradictions": [{"topic": "...", "stances": [...]}],
    "partial_coverage": [{"models": [...], "point": "..."}],
    "unique_insights": [{"model": "...", "insight": "..."}],
    "blind_spots": ["..."]
  },
  "synthesis": "...",
  "total_latency_ms": 5432
}
```

## Tips

- **For research/analysis:** Use `quality` or `deepthink` presets
- **For coding:** Use `--panel` with code-specialized models
- **For cost control:** Use `budget` preset or mix free + paid models
- **For local-only:** Point `--base-url` to Ollama/vLLM with local models
- **Force fusion:** Use `--force-fusion` to skip OpenRouter's complexity heuristic

## Limitations

- Web search/fetch not implemented (OpenRouter-specific server tool)
- No automatic complexity detection (OpenRouter decides when to fuse)
- Pricing is not tracked (you manage your own API costs)
- Panel models must share the same API endpoint (no mixed providers)

## License

MIT
