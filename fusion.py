#!/usr/bin/env python3
"""
Local Fusion - Multi-Model Deliberation Engine
Inspired by OpenRouter's Fusion (https://openrouter.ai/fusion)

Runs your prompt through multiple LLMs in parallel, uses a judge model
to analyze their outputs, and synthesizes the best combined response.

Usage:
    python fusion.py "Your prompt here"
    python fusion.py --preset budget "Your prompt"
    python fusion.py --panel gpt-4o llama3:70b claude-3-opus --judge gpt-4o "Your prompt"
    python fusion.py --config fusion.json "Your prompt"
    echo "Your prompt" | python fusion.py --stdin

Requires: pip install httpx rich
Env vars: OPENAI_API_KEY (or --api-key), OPENAI_BASE_URL (or --base-url)
"""

import asyncio
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import httpx
except ImportError:
    print("Error: httpx required. Install with: pip install httpx")
    sys.exit(1)

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.markdown import Markdown
    from rich.syntax import Syntax
    from rich.live import Live
    from rich.spinner import Spinner
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    print("Warning: rich not installed. Install with: pip install rich")
    print("Running in plain mode.\n")


# ─── Configuration ────────────────────────────────────────────────────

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

PRESETS = {
    "quality": {
        "panel": [
            "anthropic/claude-sonnet-4-20250514",
            "openai/gpt-4o",
            "google/gemini-2.5-pro-preview-05-06",
        ],
        "judge": "openai/gpt-4o",
    },
    "budget": {
        "panel": [
            "openai/gpt-4o-mini",
            "google/gemini-2.0-flash-001",
            "meta-llama/llama-4-maverick",
        ],
        "judge": "openai/gpt-4o-mini",
    },
    "deepthink": {
        "panel": [
            "anthropic/claude-sonnet-4-20250514",
            "openai/gpt-4o",
            "google/gemini-2.5-pro-preview-05-06",
            "deepseek/deepseek-chat",
            "meta-llama/llama-4-maverick",
        ],
        "judge": "anthropic/claude-sonnet-4-20250514",
    },
}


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
    total_tokens: int = 0


# ─── API Client ───────────────────────────────────────────────────────

class LLMClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 120):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10),
            limits=httpx.Limits(max_connections=20),
        )

    async def close(self):
        await self._client.aclose()

    async def chat(
        self,
        model: str,
        messages: list[dict],
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        response_format: Optional[dict] = None,
    ) -> tuple[str, float, Optional[int]]:
        """Send a chat completion request. Returns (content, latency_ms, tokens)."""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend(messages)

        payload = {
            "model": model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        start = time.monotonic()
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/chat/completions",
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

        except httpx.HTTPStatusError as e:
            latency = (time.monotonic() - start) * 1000
            raise RuntimeError(
                f"HTTP {e.response.status_code}: {e.response.text[:200]}"
            ) from e
        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            raise RuntimeError(f"Request failed: {e}") from e


# ─── Pipeline ─────────────────────────────────────────────────────────

async def run_panel(
    client: LLMClient,
    models: list[str],
    prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> list[PanelResponse]:
    """Run the prompt through all panel models in parallel."""

    async def _call_one(model: str) -> PanelResponse:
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
        except Exception as e:
            latency = (time.monotonic() - t0) * 1000
            return PanelResponse(
                model=model, content="", latency_ms=latency,
                error=str(e),
            )

    tasks = [_call_one(m) for m in models]
    return await asyncio.gather(*tasks)


async def run_judge(
    client: LLMClient,
    judge_model: str,
    original_prompt: str,
    panel_responses: list[PanelResponse],
    max_tokens: int = 4096,
) -> JudgeAnalysis:
    """Have the judge model analyze all panel responses."""

    # Build the judge input
    judge_input_parts = [
        f"## Original Prompt\n{original_prompt}\n",
        "## Panel Responses\n",
    ]
    for i, resp in enumerate(panel_responses, 1):
        if resp.error:
            judge_input_parts.append(f"### Response {i} ({resp.model}) [ERROR]\n{resp.error}\n")
        else:
            judge_input_parts.append(f"### Response {i} ({resp.model})\n{resp.content}\n")

    judge_input = "\n".join(judge_input_parts)

    content, latency, tokens = await client.chat(
        model=judge_model,
        messages=[{"role": "user", "content": judge_input}],
        system=JUDGE_SYSTEM_PROMPT,
        temperature=0.3,
        max_tokens=max_tokens,
    )

    # Parse the JSON analysis
    # Strip markdown fences if present
    cleaned = content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = lines[1:]  # Remove opening fence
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
        # If JSON parsing fails, return raw as consensus
        return JudgeAnalysis(
            consensus=[f"Judge output (raw): {cleaned[:500]}"],
            raw_json=cleaned,
        )


async def run_synthesis(
    client: LLMClient,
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

    content, latency, tokens = await client.chat(
        model=judge_model,
        messages=[{"role": "user", "content": synthesis_input}],
        system=SYNTHESIS_SYSTEM_PROMPT,
        temperature=0.7,
        max_tokens=max_tokens,
    )
    return content


async def run_fusion(
    client: LLMClient,
    prompt: str,
    panel_models: list[str],
    judge_model: str,
    verbose: bool = False,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    no_synthesize: bool = False,
) -> FusionResult:
    """Run the full fusion pipeline."""
    result = FusionResult()
    t0 = time.monotonic()

    console = Console() if HAS_RICH else None

    # Step 1: Panel
    if console:
        console.print("\n[bold cyan]Step 1/3:[/] Dispatching to panel models...")
        for m in panel_models:
            console.print(f"  [dim]→ {m}[/]")
    else:
        print(f"\nStep 1/3: Dispatching to {len(panel_models)} panel models...")

    result.panel_responses = await run_panel(
        client, panel_models, prompt, temperature=temperature, max_tokens=max_tokens
    )

    # Report panel results
    if console:
        table = Table(title="Panel Responses", show_lines=True)
        table.add_column("Model", style="cyan", max_width=30)
        table.add_column("Status", max_width=10)
        table.add_column("Latency", max_width=12)
        table.add_column("Preview", max_width=60)
        for resp in result.panel_responses:
            status = "[red]ERROR[/]" if resp.error else "[green]OK[/]"
            preview = (resp.content[:80] + "...") if len(resp.content) > 80 else resp.content
            if resp.error:
                preview = resp.error[:80]
            table.add_row(
                resp.model, status,
                f"{resp.latency_ms:.0f}ms",
                preview.replace("\n", " "),
            )
        console.print(table)
    else:
        for resp in result.panel_responses:
            status = "ERROR" if resp.error else "OK"
            print(f"  {resp.model}: {status} ({resp.latency_ms:.0f}ms)")

    # Check for all failures
    successful = [r for r in result.panel_responses if not r.error]
    if not successful:
        result.total_latency_ms = (time.monotonic() - t0) * 1000
        if console:
            console.print("[bold red]All panel models failed![/]")
        else:
            print("All panel models failed!")
        return result

    # Step 2: Judge
    if console:
        console.print(f"\n[bold cyan]Step 2/3:[/] Running judge analysis ({judge_model})...")
    else:
        print(f"\nStep 2/3: Running judge analysis ({judge_model})...")

    result.analysis = await run_judge(
        client, judge_model, prompt, result.panel_responses, max_tokens=max_tokens
    )

    if console and result.analysis:
        console.print("[green]Analysis complete.[/]")
        if verbose and result.analysis.raw_json:
            console.print(Panel(
                Syntax(result.analysis.raw_json, "json", theme="monokai"),
                title="Judge Analysis JSON",
                border_style="dim",
            ))

    # Step 3: Synthesis (skip if --no-synthesize)
    if no_synthesize:
        if console:
            console.print("\n[dim]Skipping synthesis (--no-synthesize)[/]")
        else:
            print("\nSkipping synthesis (--no-synthesize)")
        result.total_latency_ms = (time.monotonic() - t0) * 1000
        return result

    if console:
        console.print(f"\n[bold cyan]Step 3/3:[/] Synthesizing final answer ({judge_model})...")
    else:
        print(f"\nStep 3/3: Synthesizing final answer ({judge_model})...")

    result.synthesis = await run_synthesis(
        client, judge_model, prompt, result.analysis, max_tokens=max_tokens
    )
    result.total_latency_ms = (time.monotonic() - t0) * 1000

    return result


# ─── Output Formatting ────────────────────────────────────────────────

def print_result(result: FusionResult, verbose: bool = False):
    """Pretty-print the fusion result."""
    console = Console() if HAS_RICH else None

    if console:
        console.print("\n" + "=" * 70)
        console.print("[bold green]FUSION RESULT[/]")
        console.print("=" * 70)

        # Stats
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("Key", style="dim")
        table.add_column("Value")
        table.add_row("Total latency", f"{result.total_latency_ms:.0f}ms")
        successful = [r for r in result.panel_responses if not r.error]
        table.add_row("Models succeeded", f"{len(successful)}/{len(result.panel_responses)}")
        if result.analysis:
            table.add_row("Consensus points", str(len(result.analysis.consensus)))
            table.add_row("Contradictions", str(len(result.analysis.contradictions)))
            table.add_row("Unique insights", str(len(result.analysis.unique_insights)))
        console.print(table)
        console.print()

        # Analysis breakdown
        if result.analysis and verbose:
            if result.analysis.consensus:
                console.print("[bold]Consensus (high confidence):[/]")
                for c in result.analysis.consensus:
                    console.print(f"  ✓ {c}")
                console.print()

            if result.analysis.contradictions:
                console.print("[bold]Contradictions:[/]")
                for c in result.analysis.contradictions:
                    console.print(f"  ⚡ {c.get('topic', 'N/A')}")
                    for s in c.get("stances", []):
                        console.print(f"     {s.get('model', '?')}: {s.get('stance', '?')}")
                console.print()

            if result.analysis.unique_insights:
                console.print("[bold]Unique Insights:[/]")
                for u in result.analysis.unique_insights:
                    console.print(f"  💡 {u.get('model', '?')}: {u.get('insight', '?')}")
                console.print()

            if result.analysis.blind_spots:
                console.print("[bold]Blind Spots:[/]")
                for b in result.analysis.blind_spots:
                    console.print(f"  ⚠ {b}")
                console.print()

        # Final synthesis
        console.print(Panel(
            Markdown(result.synthesis) if result.synthesis else "[red]No synthesis produced[/]",
            title="[bold]Synthesized Answer[/]",
            border_style="green",
        ))

    else:
        # Plain text output
        print("\n" + "=" * 70)
        print("FUSION RESULT")
        print("=" * 70)
        print(f"Total latency: {result.total_latency_ms:.0f}ms")
        print(f"Models succeeded: {len([r for r in result.panel_responses if not r.error])}/{len(result.panel_responses)}")
        print()

        if result.analysis and verbose:
            if result.analysis.consensus:
                print("Consensus:")
                for c in result.analysis.consensus:
                    print(f"  - {c}")
            if result.analysis.contradictions:
                print("\nContradictions:")
                for c in result.analysis.contradictions:
                    print(f"  - {c.get('topic', 'N/A')}")
            if result.analysis.unique_insights:
                print("\nUnique Insights:")
                for u in result.analysis.unique_insights:
                    print(f"  - {u.get('model', '?')}: {u.get('insight', '?')}")
            print()

        print("--- Synthesized Answer ---")
        print(result.synthesis or "No synthesis produced")
        print("--- End ---")


def export_json(result: FusionResult) -> str:
    """Export the full result as JSON."""
    data = {
        "panel_responses": [
            {
                "model": r.model,
                "content": r.content,
                "latency_ms": r.latency_ms,
                "tokens": r.tokens,
                "error": r.error,
            }
            for r in result.panel_responses
        ],
        "analysis": {
            "consensus": result.analysis.consensus if result.analysis else [],
            "contradictions": result.analysis.contradictions if result.analysis else [],
            "partial_coverage": result.analysis.partial_coverage if result.analysis else [],
            "unique_insights": result.analysis.unique_insights if result.analysis else [],
            "blind_spots": result.analysis.blind_spots if result.analysis else [],
        } if result.analysis else None,
        "synthesis": result.synthesis,
        "total_latency_ms": result.total_latency_ms,
    }
    return json.dumps(data, indent=2)


# ─── CLI ──────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fusion",
        description="Local Fusion — Multi-Model Deliberation Engine",
        epilog="Examples:\n"
               "  python fusion.py 'What is quantum computing?'\n"
               "  python fusion.py --preset budget 'Compare Python and Rust'\n"
               "  python fusion.py --panel gpt-4o llama3:70b --judge gpt-4o 'Explain transformers'\n"
               "  python fusion.py --base-url http://localhost:11434/v1 --panel llama3:70b mistral 'Hello'\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("prompt", nargs="?", help="The prompt to fuse (or use --stdin)")
    parser.add_argument("--stdin", action="store_true", help="Read prompt from stdin")

    # Model configuration
    model_group = parser.add_argument_group("model configuration")
    model_group.add_argument(
        "--preset", choices=list(PRESETS.keys()),
        help=f"Use a preset: {', '.join(PRESETS.keys())}",
    )
    model_group.add_argument(
        "--panel", nargs="+", metavar="MODEL",
        help="Panel models (space-separated)",
    )
    model_group.add_argument(
        "--judge", metavar="MODEL",
        help="Judge/synthesis model",
    )
    model_group.add_argument(
        "--config", type=Path, metavar="FILE",
        help="JSON config file with panel and judge models",
    )

    # API configuration
    api_group = parser.add_argument_group("API configuration")
    api_group.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api"),
        help="OpenAI-compatible API base URL (env: OPENAI_BASE_URL)",
    )
    api_group.add_argument(
        "--api-key", default=os.environ.get("OPENAI_API_KEY", ""),
        help="API key (env: OPENAI_API_KEY)",
    )

    # Options
    opt_group = parser.add_argument_group("options")
    opt_group.add_argument(
        "--temperature", type=float, default=0.7,
        help="Temperature for panel models (default: 0.7)",
    )
    opt_group.add_argument(
        "--max-tokens", type=int, default=4096,
        help="Max tokens per response (default: 4096)",
    )
    opt_group.add_argument(
        "--timeout", type=float, default=120,
        help="Request timeout in seconds (default: 120)",
    )
    opt_group.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show detailed analysis breakdown",
    )
    opt_group.add_argument(
        "--json", dest="json_output", action="store_true",
        help="Output full result as JSON",
    )
    opt_group.add_argument(
        "--save", type=Path, metavar="FILE",
        help="Save JSON result to file",
    )
    opt_group.add_argument(
        "--no-synthesize", action="store_true",
        help="Skip synthesis step, only run panel + judge analysis",
    )
    opt_group.add_argument(
        "--list-presets", action="store_true",
        help="List available presets and exit",
    )
    opt_group.add_argument(
        "--dry-run", action="store_true",
        help="Show configuration and estimated token cost without calling APIs",
    )

    return parser


def load_config(path: Path) -> dict:
    """Load a JSON config file."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Config file not found: {path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in config file {path}: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: Could not read config file {path}: {e}")
        sys.exit(1)


def get_prompt_from_args(args) -> str:
    """Get the prompt from CLI args or stdin."""
    if args.stdin:
        return sys.stdin.read().strip()
    if args.prompt:
        return args.prompt
    # Try reading from stdin if it's not a terminal
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return ""


async def main():
    parser = build_parser()
    args = parser.parse_args()

    # List presets
    if args.list_presets:
        print("Available presets:\n")
        for name, preset in PRESETS.items():
            print(f"  {name}:")
            print(f"    Panel: {', '.join(preset['panel'])}")
            print(f"    Judge: {preset['judge']}")
            print()
        return

    # Get prompt
    prompt = get_prompt_from_args(args)
    if not prompt:
        parser.error("No prompt provided. Pass it as an argument or use --stdin.")

    # Resolve configuration
    panel_models = None
    judge_model = None

    if args.config:
        config = load_config(args.config)
        panel_models = config.get("panel", config.get("analysis_models"))
        judge_model = config.get("judge", config.get("model"))

    if args.panel:
        panel_models = args.panel

    if args.judge:
        judge_model = args.judge

    if args.preset:
        preset = PRESETS[args.preset]
        panel_models = panel_models or preset["panel"]
        judge_model = judge_model or preset["judge"]

    # Defaults
    if not panel_models:
        panel_models = PRESETS["quality"]["panel"]
    if not judge_model:
        judge_model = panel_models[0]  # Use first panel model as judge

    # Dry run: show what would happen and exit
    if args.dry_run:
        panel_count = len(panel_models)
        est_panel_tokens = panel_count * 4096
        est_judge_tokens = 4096
        est_synthesis_tokens = 4096
        est_total_tokens = est_panel_tokens + est_judge_tokens + est_synthesis_tokens

        if HAS_RICH:
            console = Console()
            console.print("\n[bold yellow]DRY RUN — no API calls will be made[/]\n")
            table = Table(title="Dry Run Summary", show_lines=True, border_style="yellow")
            table.add_column("Setting", style="bold")
            table.add_column("Value")
            table.add_row("Base URL", args.base_url)
            table.add_row("Panel Models", "\n".join(f"  • {m}" for m in panel_models))
            table.add_row("Judge Model", judge_model)
            table.add_row("Panel Count", str(panel_count))
            table.add_row("Est. Panel Tokens", f"{est_panel_tokens:,} ({panel_count} × 4,096)")
            table.add_row("Est. Judge Tokens", f"{est_judge_tokens:,}")
            table.add_row("Est. Synthesis Tokens", f"{est_synthesis_tokens:,}")
            table.add_row("Est. Total Tokens", f"[bold]{est_total_tokens:,}[/bold]")
            table.add_row("Prompt Preview", prompt[:120] + ("..." if len(prompt) > 120 else ""))
            console.print(table)
        else:
            print("DRY RUN — no API calls will be made\n")
            print(f"  Base URL:        {args.base_url}")
            print(f"  Panel Models:    {', '.join(panel_models)}")
            print(f"  Judge Model:     {judge_model}")
            print(f"  Panel Count:     {panel_count}")
            print(f"  Est. Tokens:     {est_panel_tokens:,} (panel) + {est_judge_tokens:,} (judge) + {est_synthesis_tokens:,} (synthesis) = {est_total_tokens:,}")
            print(f"  Prompt Preview:  {prompt[:120]}")
        sys.exit(0)

    # API key
    api_key = args.api_key
    if not api_key:
        print("Error: No API key. Set OPENAI_API_KEY or use --api-key.")
        print("For OpenRouter: export OPENAI_API_KEY=sk-or-...")
        print("For Ollama:     export OPENAI_API_KEY=ollama (any value)")
        sys.exit(1)

    # Print config
    if HAS_RICH:
        console = Console()
        console.print("\n[bold]Local Fusion[/bold] — Multi-Model Deliberation Engine\n")
        config_table = Table(show_header=False, box=None, padding=(0, 2))
        config_table.add_column("Key", style="dim")
        config_table.add_column("Value")
        config_table.add_row("Base URL", args.base_url)
        config_table.add_row("Panel", ", ".join(panel_models))
        config_table.add_row("Judge", judge_model)
        config_table.add_row("Prompt", prompt[:80] + ("..." if len(prompt) > 80 else ""))
        console.print(config_table)
    else:
        print(f"\nLocal Fusion — Multi-Model Deliberation Engine")
        print(f"Base URL: {args.base_url}")
        print(f"Panel: {', '.join(panel_models)}")
        print(f"Judge: {judge_model}")
        print(f"Prompt: {prompt[:80]}...")

    # Create client and run
    client = LLMClient(
        base_url=args.base_url,
        api_key=api_key,
        timeout=args.timeout,
    )

    try:
        result = await run_fusion(
            client=client,
            prompt=prompt,
            panel_models=panel_models,
            judge_model=judge_model,
            verbose=args.verbose,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            no_synthesize=args.no_synthesize,
        )

        # Output
        if args.json_output:
            print(export_json(result))
        elif result.synthesis and not args.no_synthesize:
            print_result(result, verbose=args.verbose)
        else:
            # Panel-only mode
            if HAS_RICH:
                console.print("\n[bold yellow]Panel-only mode (no synthesis)[/]\n")
            else:
                print("\nPanel-only mode (no synthesis)\n")
            for resp in result.panel_responses:
                status = "ERROR" if resp.error else "OK"
                print(f"\n--- {resp.model} ({status}, {resp.latency_ms:.0f}ms) ---")
                if resp.error:
                    print(f"Error: {resp.error}")
                else:
                    print(resp.content)

        # Save to file
        if args.save:
            args.save.write_text(export_json(result))
            if HAS_RICH:
                console.print(f"\n[dim]Result saved to {args.save}[/]")
            else:
                print(f"\nResult saved to {args.save}")

    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
