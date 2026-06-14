"""Fusion plugin — multi-model deliberation engine for Hermes.

Registers a ``fusion`` tool that runs prompts through multiple LLMs in parallel,
analyzes their outputs with a judge model, and synthesizes the best combined
response. Powered by OpenCode Zen free models.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from plugins.fusion.client import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_PANEL_MODELS,
    PRESETS,
    FusionResult,
    run_fusion,
)
from tools.registry import tool_error, tool_result


# ─── Tool Schema ──────────────────────────────────────────────────────

FUSION_TOOL_SCHEMA = {
    "name": "fusion",
    "description": (
        "Multi-model deliberation engine. Runs your prompt through multiple LLMs "
        "in parallel, uses a judge model to analyze their outputs for consensus, "
        "contradictions, unique insights, and blind spots, then synthesizes the "
        "best combined response. Use for research, analysis, expert critique, or "
        "any task where the cost of being wrong outweighs a few extra completions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The prompt to send through the fusion pipeline",
            },
            "preset": {
                "type": "string",
                "description": "Preset configuration: 'quality' (default), 'budget', or 'deepthink'",
                "enum": ["quality", "budget", "deepthink"],
            },
            "panel_models": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Override panel models (list of model names)",
            },
            "judge_model": {
                "type": "string",
                "description": "Override the judge/synthesis model",
            },
            "temperature": {
                "type": "number",
                "description": "Temperature for panel models (default: 0.7)",
            },
            "max_tokens": {
                "type": "integer",
                "description": "Max tokens per response (default: 4096)",
            },
        },
        "required": ["prompt"],
    },
}


# ─── Handler ──────────────────────────────────────────────────────────


def _format_result(result: FusionResult) -> dict[str, Any]:
    """Format a FusionResult into a JSON-serializable dict."""
    successful = [r for r in result.panel_responses if not r.error]
    failed = [r for r in result.panel_responses if r.error]

    panel_info = []
    for resp in result.panel_responses:
        entry: dict[str, Any] = {
            "model": resp.model,
            "latency_ms": round(resp.latency_ms),
        }
        if resp.error:
            entry["error"] = resp.error
        else:
            entry["content_preview"] = resp.content[:200] + ("..." if len(resp.content) > 200 else "")
            if resp.tokens:
                entry["tokens"] = resp.tokens
        panel_info.append(entry)

    output: dict[str, Any] = {
        "success": len(successful) > 0,
        "panel_count": len(result.panel_responses),
        "successful_count": len(successful),
        "failed_count": len(failed),
        "total_latency_ms": round(result.total_latency_ms),
        "panel": panel_info,
    }

    if result.analysis:
        output["analysis"] = {
            "consensus": result.analysis.consensus,
            "contradictions": result.analysis.contradictions,
            "unique_insights": result.analysis.unique_insights,
            "blind_spots": result.analysis.blind_spots,
        }

    if result.synthesis:
        output["synthesis"] = result.synthesis

    return output


def _handle_fusion(**kwargs: Any) -> str:
    """Handle a fusion tool call."""
    prompt = kwargs.get("prompt", "")
    if not prompt:
        return tool_error("No prompt provided")

    preset_name = kwargs.get("preset", "quality")
    preset = PRESETS.get(preset_name, PRESETS["quality"])

    panel_models = kwargs.get("panel_models") or preset["panel"]
    judge_model = kwargs.get("judge_model") or preset["judge"]
    temperature = float(kwargs.get("temperature", 0.7))
    max_tokens = int(kwargs.get("max_tokens", 4096))

    try:
        result = asyncio.run(run_fusion(
            prompt=prompt,
            panel_models=panel_models,
            judge_model=judge_model,
            temperature=temperature,
            max_tokens=max_tokens,
        ))
    except Exception as exc:
        return tool_error(f"Fusion pipeline failed: {exc}")

    formatted = _format_result(result)
    return tool_result(json.dumps(formatted, indent=2))


# ─── Plugin Registration ──────────────────────────────────────────────


def register(ctx) -> None:
    """Register the fusion tool. Called once by the plugin loader."""
    ctx.register_tool(
        name="fusion",
        toolset="fusion",
        schema=FUSION_TOOL_SCHEMA,
        handler=lambda args, **kw: _handle_fusion(**args),
        description="Multi-model deliberation engine (panel + judge + synthesis)",
        emoji="🔀",
    )
