"""Fusion client — async multi-model deliberation pipeline.

Runs a prompt through multiple LLMs in parallel, uses a judge model to
analyze their outputs, and synthesizes the best combined response.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

# ─── Configuration ────────────────────────────────────────────────────

DEFAULT_BASE_URL = "https://opencode.ai/zen/v1"
DEFAULT_API_KEY = "public"

DEFAULT_PANEL_MODELS = [
    "deepseek-v4-flash-free",
    "mimo-v2.5-free",
    "nemotron-3-ultra-free",
]
DEFAULT_JUDGE_MODEL = "mimo-v2.5-free"

PRESETS = {
    "quality": {
        "panel": [
            "deepseek-v4-flash-free",
            "mimo-v2.5-free",
            "nemotron-3-ultra-free",
        ],
        "judge": "mimo-v2.5-free",
    },
    "budget": {
        "panel": [
            "deepseek-v4-flash-free",
            "nemotron-3-ultra-free",
        ],
        "judge": "deepseek-v4-flash-free",
    },
    "deepthink": {
        "panel": [
            "deepseek-v4-flash-free",
            "mimo-v2.5-free",
            "nemotron-3-ultra-free",
        ],
        "judge": "mimo-v2.5-free",
    },
}

JUDGE_SYSTEM_PROMPT = """You are a critical analysis model. Your job is to compare multiple AI responses to the same prompt and produce a structured analysis.

For each response, evaluate:
1. Factual accuracy
2. Depth of reasoning
3. Completeness of coverage
4. Clarity of presentation

Then produce a JSON object with exactly these fields:
{
  "consensus": ["Points most models agree on (high confidence)"],
  "contradictions": [
    {"topic": "topic", "stances": [{"model": "model_name", "stance": "their position"}]}
  ],
  "partial_coverage": [
    {"models": ["model_names"], "point": "Only some models covered this"}
  ],
  "unique_insights": [
    {"model": "model_name", "insight": "Something only this model raised"}
  ],
  "blind_spots": ["Topics no model addressed"]
}

Be specific. Name the models. Quote key claims. Do NOT produce a final answer — your job is analysis only.
Output ONLY the JSON object, no markdown fences, no explanation."""

SYNTHESIS_SYSTEM_PROMPT = """You are a synthesis model. You receive structured analysis of multiple AI responses to the same prompt. Your job is to write a single, superior response that:

1. Incorporates the consensus points (high confidence)
2. Addresses contradictions by presenting both sides fairly or explaining which is more supported
3. Includes partially-covered insights with appropriate caveats
4. Preserves unique insights from individual models
5. Fills blind spots with your own knowledge where appropriate

Write the best possible answer. Be comprehensive but not verbose. Use clear structure.
Do NOT reference "the analysis" or "other models" — just write the answer as if it were your own.
Do NOT output JSON — write natural language."""


# ─── Data Models ──────────────────────────────────────────────────────


@dataclass
class PanelResponse:
    model: str
    content: str
    latency_ms: float
    tokens: Optional[int] = None
    error: Optional[str] = None


@dataclass
class JudgeAnalysis:
    consensus: list[str] = field(default_factory=list)
    contradictions: list[dict] = field(default_factory=list)
    partial_coverage: list[dict] = field(default_factory=list)
    unique_insights: list[dict] = field(default_factory=list)
    blind_spots: list[str] = field(default_factory=list)
    raw_json: Optional[str] = None


@dataclass
class FusionResult:
    panel_responses: list[PanelResponse] = field(default_factory=list)
    analysis: Optional[JudgeAnalysis] = None
    synthesis: Optional[str] = None
    total_latency_ms: float = 0


# ─── API Client ───────────────────────────────────────────────────────


class FusionClient:
    """Async HTTP client for OpenAI-compatible chat completions."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        timeout: float = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10),
            limits=httpx.Limits(max_connections=20),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> tuple[str, float, Optional[int]]:
        """Send a chat completion request. Returns (content, latency_ms, tokens)."""
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend(messages)

        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        start = time.monotonic()
        resp = await self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        latency = (time.monotonic() - start) * 1000

        content = data["choices"][0]["message"]["content"]
        tokens = data.get("usage", {}).get("total_tokens")
        return content, latency, tokens


# ─── Pipeline ─────────────────────────────────────────────────────────


async def _call_model(
    client: FusionClient,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> PanelResponse:
    """Call a single model and return a PanelResponse."""
    t0 = time.monotonic()
    try:
        content, latency, tokens = await client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return PanelResponse(
            model=model, content=content,
            latency_ms=latency, tokens=tokens,
        )
    except Exception as exc:
        latency = (time.monotonic() - t0) * 1000
        return PanelResponse(
            model=model, content="", latency_ms=latency,
            error=str(exc),
        )


async def run_panel(
    client: FusionClient,
    models: list[str],
    prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> list[PanelResponse]:
    """Run the prompt through all panel models in parallel."""
    tasks = [
        _call_model(client, m, prompt, temperature, max_tokens)
        for m in models
    ]
    return await asyncio.gather(*tasks)


async def run_judge(
    client: FusionClient,
    judge_model: str,
    original_prompt: str,
    panel_responses: list[PanelResponse],
    max_tokens: int = 4096,
) -> JudgeAnalysis:
    """Have the judge model analyze all panel responses."""
    parts = [
        f"## Original Prompt\n{original_prompt}\n",
        "## Panel Responses\n",
    ]
    for i, resp in enumerate(panel_responses, 1):
        if resp.error:
            parts.append(f"### Response {i} ({resp.model}) [ERROR]\n{resp.error}\n")
        else:
            parts.append(f"### Response {i} ({resp.model})\n{resp.content}\n")

    content, _latency, _tokens = await client.chat(
        model=judge_model,
        messages=[{"role": "user", "content": "\n".join(parts)}],
        system=JUDGE_SYSTEM_PROMPT,
        temperature=0.3,
        max_tokens=max_tokens,
    )

    # Strip markdown fences if present
    cleaned = content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines)

    try:
        data = json.loads(cleaned)
        return JudgeAnalysis(
            consensus=data.get("consensus", []),
            contradictions=data.get("contradictions", []),
            partial_coverage=data.get("partial_coverage", []),
            unique_insights=data.get("unique_insights", []),
            blind_spots=data.get("blind_spots", []),
            raw_json=cleaned,
        )
    except json.JSONDecodeError:
        return JudgeAnalysis(
            consensus=[f"Judge output (raw): {cleaned[:500]}"],
            raw_json=cleaned,
        )


async def run_synthesis(
    client: FusionClient,
    judge_model: str,
    original_prompt: str,
    analysis: JudgeAnalysis,
    max_tokens: int = 4096,
) -> str:
    """Have the outer model write the final synthesized answer."""
    synthesis_input = f"""## Original Prompt
{original_prompt}

## Structured Analysis of Panel Responses

### Consensus (high confidence)
{json.dumps(analysis.consensus, indent=2)}

### Contradictions
{json.dumps(analysis.contradictions, indent=2)}

### Partial Coverage
{json.dumps(analysis.partial_coverage, indent=2)}

### Unique Insights
{json.dumps(analysis.unique_insights, indent=2)}

### Blind Spots
{json.dumps(analysis.blind_spots, indent=2)}

---

Based on this analysis, write the best possible answer to the original prompt."""

    content, _latency, _tokens = await client.chat(
        model=judge_model,
        messages=[{"role": "user", "content": synthesis_input}],
        system=SYNTHESIS_SYSTEM_PROMPT,
        temperature=0.7,
        max_tokens=max_tokens,
    )
    return content


async def run_fusion(
    prompt: str,
    panel_models: Optional[list[str]] = None,
    judge_model: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    timeout: float = 120,
) -> FusionResult:
    """Run the full fusion pipeline and return the result."""
    panel_models = panel_models or DEFAULT_PANEL_MODELS
    judge_model = judge_model or DEFAULT_JUDGE_MODEL

    client = FusionClient(base_url=base_url, api_key=api_key, timeout=timeout)
    t0 = time.monotonic()
    result = FusionResult()

    try:
        # Step 1: Panel
        result.panel_responses = await run_panel(
            client, panel_models, prompt, temperature, max_tokens,
        )

        successful = [r for r in result.panel_responses if not r.error]
        if not successful:
            result.total_latency_ms = (time.monotonic() - t0) * 1000
            return result

        # Step 2: Judge
        result.analysis = await run_judge(
            client, judge_model, prompt, result.panel_responses, max_tokens,
        )

        # Step 3: Synthesis
        result.synthesis = await run_synthesis(
            client, judge_model, prompt, result.analysis, max_tokens,
        )
        result.total_latency_ms = (time.monotonic() - t0) * 1000

    finally:
        await client.close()

    return result
