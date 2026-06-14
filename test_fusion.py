"""Unit tests for the Local Fusion pipeline."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fusion import (
    FusionResult,
    JudgeAnalysis,
    LLMClient,
    PRESETS,
    PanelResponse,
    run_judge,
    run_panel,
    run_synthesis,
)


# ─── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def mock_httpx_client():
    """Return a mock httpx.AsyncClient with .post and .aclose."""
    client = AsyncMock()
    client.aclose = AsyncMock()
    return client


@pytest.fixture
def llm_client(mock_httpx_client):
    """Create an LLMClient with a mocked internal httpx client."""
    with patch("fusion.httpx") as mock_httpx:
        mock_httpx.AsyncClient.return_value = mock_httpx_client
        mock_httpx.Timeout.return_value = MagicMock()
        mock_httpx.Limits.return_value = MagicMock()
        client = LLMClient(
            base_url="http://localhost:8000/",
            api_key="test-key",
            timeout=30,
        )
        client._client = mock_httpx_client
        return client


def _make_ok_response(content="Hello", usage_tokens=100):
    """Build a mock httpx.Response for a successful chat completion."""
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "choices": [{"message": {"content": content}}],
        "usage": {"total_tokens": usage_tokens},
    }
    return resp


def _make_error_response(status_code=500, text="Internal Error"):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.raise_for_status.side_effect = Exception("HTTP status error")
    return resp


# ─── 1. LLMClient.chat() ─────────────────────────────────────────────


class TestLLMClientChat:
    def test_returns_content_latency_tokens(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response("Answer", 42)
        content, latency, tokens = asyncio.get_event_loop().run_until_complete(
            llm_client.chat("m1", [{"role": "user", "content": "hi"}])
        )
        assert content == "Answer"
        assert tokens == 42
        assert isinstance(latency, float)

    def test_request_url_and_headers(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response()
        asyncio.get_event_loop().run_until_complete(
            llm_client.chat("gpt-4o", [{"role": "user", "content": "ping"}])
        )
        call_args, call_kwargs = mock_httpx_client.post.call_args
        url = call_args[0]
        assert url == "http://localhost:8000/v1/chat/completions"
        headers = call_kwargs.get("headers", {})
        assert headers.get("Authorization") == "Bearer test-key"

        payload = call_kwargs.get("json", {})
        assert payload["model"] == "gpt-4o"
        assert payload["messages"] == [{"role": "user", "content": "ping"}]
        assert "temperature" in payload
        assert "max_tokens" in payload

    def test_system_message_prepended(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response()
        asyncio.get_event_loop().run_until_complete(
            llm_client.chat(
                "m1",
                [{"role": "user", "content": "hi"}],
                system="You are helpful.",
            )
        )
        payload = mock_httpx_client.post.call_args.kwargs["json"]
        msgs = payload["messages"]
        assert msgs[0] == {"role": "system", "content": "You are helpful."}
        assert msgs[1] == {"role": "user", "content": "hi"}

    def test_response_format_forwarded(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response()
        rf = {"type": "json_object"}
        asyncio.get_event_loop().run_until_complete(
            llm_client.chat("m1", [{"role": "user", "content": "hi"}], response_format=rf)
        )
        payload = mock_httpx_client.post.call_args.kwargs["json"]
        assert payload["response_format"] == rf

    def test_http_error_raises_runtime_error(self, llm_client, mock_httpx_client):
        mock_resp = _make_error_response(429, "Rate limited")
        # Simulate httpx.HTTPStatusError
        import httpx
        error_resp = MagicMock()
        error_resp.status_code = 429
        error_resp.text = "Rate limited"
        http_error = httpx.HTTPStatusError(
            "429", request=MagicMock(), response=error_resp
        )
        mock_httpx_client.post.return_value = _make_ok_response()
        # Patch raise_for_status to raise
        bad_resp = _make_ok_response()
        bad_resp.raise_for_status.side_effect = http_error
        mock_httpx_client.post.return_value = bad_resp

        with pytest.raises(RuntimeError, match="HTTP 429"):
            asyncio.get_event_loop().run_until_complete(
                llm_client.chat("m1", [{"role": "user", "content": "hi"}])
            )

    def test_connection_error_raises_runtime_error(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.side_effect = ConnectionError("refused")
        with pytest.raises(RuntimeError, match="Request failed"):
            asyncio.get_event_loop().run_until_complete(
                llm_client.chat("m1", [{"role": "user", "content": "hi"}])
            )


# ─── 2. run_panel() ──────────────────────────────────────────────────


class TestRunPanel:
    def test_parallel_dispatch_all_succeed(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response("OK", 10)
        models = ["m1", "m2", "m3"]
        results = asyncio.get_event_loop().run_until_complete(
            run_panel(llm_client, models, "test prompt")
        )
        assert len(results) == 3
        for r in results:
            assert isinstance(r, PanelResponse)
            assert r.content == "OK"
            assert r.error is None

    def test_model_names_in_responses(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response("X", 5)
        results = asyncio.get_event_loop().run_until_complete(
            run_panel(llm_client, ["alpha", "beta"], "p")
        )
        names = {r.model for r in results}
        assert names == {"alpha", "beta"}

    def test_error_model_captured_not_raised(self, llm_client, mock_httpx_client):
        call_count = 0

        async def side_effect(*a, **kw):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("timeout")
            return _make_ok_response("ok", 5)

        mock_httpx_client.post.side_effect = side_effect
        results = asyncio.get_event_loop().run_until_complete(
            run_panel(llm_client, ["fail", "ok"], "p")
        )
        assert len(results) == 2
        errors = [r for r in results if r.error]
        successes = [r for r in results if not r.error]
        assert len(errors) == 1
        assert len(successes) == 1
        assert "timeout" in errors[0].error

    def test_all_errors_return_all_error_results(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.side_effect = ConnectionError("boom")
        results = asyncio.get_event_loop().run_until_complete(
            run_panel(llm_client, ["a", "b"], "p")
        )
        assert all(r.error for r in results)


# ─── 3. run_judge() ──────────────────────────────────────────────────


class TestRunJudge:
    def _panel_responses(self):
        return [
            PanelResponse(model="m1", content="Content from M1", latency_ms=100, tokens=50),
            PanelResponse(model="m2", content="Content from M2", latency_ms=150, tokens=60),
        ]

    def test_valid_json_parsed(self, llm_client, mock_httpx_client):
        analysis_json = json.dumps({
            "consensus": ["point A", "point B"],
            "contradictions": [],
            "partial_coverage": [],
            "unique_insights": [{"model": "m1", "insight": "xyz"}],
            "blind_spots": ["topic Z"],
        })
        mock_httpx_client.post.return_value = _make_ok_response(analysis_json, 200)
        result = asyncio.get_event_loop().run_until_complete(
            run_judge(llm_client, "judge-m", "What?", self._panel_responses())
        )
        assert isinstance(result, JudgeAnalysis)
        assert result.consensus == ["point A", "point B"]
        assert result.unique_insights == [{"model": "m1", "insight": "xyz"}]
        assert result.blind_spots == ["topic Z"]
        assert result.raw_json == analysis_json

    def test_markdown_fenced_json_stripped(self, llm_client, mock_httpx_client):
        inner = json.dumps({"consensus": ["ok"], "contradictions": [],
                            "partial_coverage": [], "unique_insights": [],
                            "blind_spots": []})
        fenced = f"```json\n{inner}\n```"
        mock_httpx_client.post.return_value = _make_ok_response(fenced, 200)
        result = asyncio.get_event_loop().run_until_complete(
            run_judge(llm_client, "j", "P", self._panel_responses())
        )
        assert result.consensus == ["ok"]

    def test_malformed_json_fallback(self, llm_client, mock_httpx_client):
        bad = "This is not JSON at all"
        mock_httpx_client.post.return_value = _make_ok_response(bad, 200)
        result = asyncio.get_event_loop().run_until_complete(
            run_judge(llm_client, "j", "P", self._panel_responses())
        )
        assert len(result.consensus) == 1
        assert "Judge output (raw)" in result.consensus[0]
        assert result.raw_json == bad

    def test_error_panel_responses_included(self, llm_client, mock_httpx_client):
        responses = [
            PanelResponse(model="m1", content="ok", latency_ms=10, error=None),
            PanelResponse(model="m2", content="", latency_ms=5, error="timeout"),
        ]
        mock_httpx_client.post.return_value = _make_ok_response(
            json.dumps({"consensus": [], "contradictions": [],
                        "partial_coverage": [], "unique_insights": [],
                        "blind_spots": []}),
            200,
        )
        result = asyncio.get_event_loop().run_until_complete(
            run_judge(llm_client, "j", "P", responses)
        )
        # Verify judge was called (it includes the error in the input)
        call_kwargs = mock_httpx_client.post.call_args.kwargs["json"]
        user_msg = call_kwargs["messages"][-1]["content"]
        assert "[ERROR]" in user_msg

    def test_system_prompt_used(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response(
            json.dumps({"consensus": [], "contradictions": [],
                        "partial_coverage": [], "unique_insights": [],
                        "blind_spots": []}),
            200,
        )
        asyncio.get_event_loop().run_until_complete(
            run_judge(llm_client, "j", "P", self._panel_responses())
        )
        payload = mock_httpx_client.post.call_args.kwargs["json"]
        msgs = payload["messages"]
        assert msgs[0]["role"] == "system"
        assert "critical analysis" in msgs[0]["content"].lower()


# ─── 4. run_synthesis() ──────────────────────────────────────────────


class TestRunSynthesis:
    def test_correct_prompt_construction(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response("Final answer", 300)
        analysis = JudgeAnalysis(
            consensus=["c1", "c2"],
            contradictions=[{"topic": "t1", "stances": []}],
            partial_coverage=[{"models": ["m1"], "point": "p1"}],
            unique_insights=[{"model": "m2", "insight": "i1"}],
            blind_spots=["b1"],
        )
        result = asyncio.get_event_loop().run_until_complete(
            run_synthesis(llm_client, "synth-model", "What is AI?", analysis)
        )
        assert result == "Final answer"

        payload = mock_httpx_client.post.call_args.kwargs["json"]
        user_msg = payload["messages"][-1]["content"]
        assert "What is AI?" in user_msg
        assert "c1" in user_msg
        assert "c2" in user_msg
        assert "t1" in user_msg
        assert "p1" in user_msg
        assert "i1" in user_msg
        assert "b1" in user_msg

    def test_system_prompt_is_synthesis_prompt(self, llm_client, mock_httpx_client):
        mock_httpx_client.post.return_value = _make_ok_response("done", 100)
        analysis = JudgeAnalysis()
        asyncio.get_event_loop().run_until_complete(
            run_synthesis(llm_client, "m", "P", analysis)
        )
        payload = mock_httpx_client.post.call_args.kwargs["json"]
        sys_msg = payload["messages"][0]["content"]
        assert "synthesis" in sys_msg.lower() or "Synthesiz" in sys_msg


# ─── 5. FusionResult dataclass ───────────────────────────────────────


class TestFusionResult:
    def test_defaults(self):
        r = FusionResult()
        assert r.panel_responses == []
        assert r.analysis is None
        assert r.synthesis is None
        assert r.total_latency_ms == 0
        assert r.total_tokens == 0

    def test_custom_values(self):
        pr = PanelResponse(model="m", content="c", latency_ms=1.0)
        ja = JudgeAnalysis(consensus=["a"])
        r = FusionResult(
            panel_responses=[pr],
            analysis=ja,
            synthesis="final",
            total_latency_ms=100.0,
            total_tokens=500,
        )
        assert len(r.panel_responses) == 1
        assert r.analysis.consensus == ["a"]
        assert r.synthesis == "final"


# ─── 6. Preset configuration ─────────────────────────────────────────


class TestPresets:
    def test_all_presets_have_panel_and_judge(self):
        for name, preset in PRESETS.items():
            assert "panel" in preset, f"Preset '{name}' missing 'panel'"
            assert "judge" in preset, f"Preset '{name}' missing 'judge'"

    def test_panel_is_nonempty_list(self):
        for name, preset in PRESETS.items():
            assert isinstance(preset["panel"], list), f"Preset '{name}' panel not list"
            assert len(preset["panel"]) > 0, f"Preset '{name}' panel is empty"

    def test_judge_is_nonempty_string(self):
        for name, preset in PRESETS.items():
            assert isinstance(preset["judge"], str), f"Preset '{name}' judge not string"
            assert len(preset["judge"]) > 0, f"Preset '{name}' judge is empty"

    def test_known_preset_names(self):
        assert set(PRESETS.keys()) == {"quality", "budget", "deepthink"}

    def test_deepthink_has_more_models(self):
        assert len(PRESETS["deepthink"]["panel"]) >= len(PRESETS["quality"]["panel"])
        assert len(PRESETS["deepthink"]["panel"]) >= len(PRESETS["budget"]["panel"])
