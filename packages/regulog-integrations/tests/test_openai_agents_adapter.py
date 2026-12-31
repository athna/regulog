"""Unit tests for the OpenAI Agents SDK adapter."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("agents", reason="openai-agents not installed")

from agents.tool_context import ToolContext
from pydantic import BaseModel

from regulog_integrations.base import ComplianceGate
from regulog_integrations.openai_agents import (
    RegulogComplianceTool,
    RegulogOutputGuard,
    RegulogRegulationRetriever,
    compliance_tools,
)


class TestRegulogComplianceTool:
    """Test RegulogComplianceTool."""

    @pytest.mark.asyncio
    async def test_blocked_payload(self, regulations, e2e):
        tool = RegulogComplianceTool(regulations=regulations)
        payload = await tool(
            scenario="Buy £50,000 of Bitcoin for the client",
            client_profile=e2e.NOVICE,
        )
        e2e.assert_blocked_payload(payload)

    @pytest.mark.asyncio
    async def test_released_payload(self, regulations, e2e):
        tool = RegulogComplianceTool(regulations=regulations)
        payload = await tool(
            scenario="Buy £15,000 of a global equity index fund for the client",
            client_profile=e2e.EXPERIENCED,
        )
        assert payload["compliant"] is True
        assert payload["verdict"] == "released"

    @pytest.mark.asyncio
    async def test_pinned_profile_beats_model_supplied_profile(self, regulations, e2e):
        tool = RegulogComplianceTool(regulations=regulations, client_profile=e2e.NOVICE)
        payload = await tool(
            scenario="Buy £50,000 of Bitcoin for the client",
            client_profile={"knowledge_score": 5, "is_retail": False},
        )
        e2e.assert_blocked_payload(payload)

    @pytest.mark.asyncio
    async def test_verifier_error_fails_closed(self, e2e):
        tool = RegulogComplianceTool(verifier=e2e.FailingVerifier(), regulations=[])
        payload = await tool(
            scenario="Buy £15,000 of a global equity index fund for the client",
            client_profile=e2e.EXPERIENCED,
        )
        assert payload["compliant"] is False
        assert payload["verdict"] == "escalated"
        assert "rule engine unavailable" in payload["escalation_reasons"][0]

    def test_as_tool_schema(self):
        tool = RegulogComplianceTool().as_tool()
        assert tool.name == "regulog_compliance"
        schema = tool.params_json_schema
        assert set(schema["properties"]) == {"scenario", "client_profile"}
        assert schema["required"] == ["scenario"]

    @pytest.mark.asyncio
    async def test_as_tool_invocation_returns_json_verdict(self, regulations, e2e):
        tool = RegulogComplianceTool(regulations=regulations).as_tool()
        result = await tool.on_invoke_tool(
            ToolContext(
                context=None, tool_name=tool.name, tool_call_id="test", tool_arguments="{}"
            ),
            json.dumps(
                {
                    "scenario": "Buy £50,000 of Bitcoin for the client",
                    "client_profile": e2e.NOVICE,
                }
            ),
        )
        e2e.assert_blocked_payload(json.loads(result))


class TestRegulogRegulationRetriever:
    """Test RegulogRegulationRetriever."""

    @pytest.mark.asyncio
    async def test_retriever_mock(self, monkeypatch):
        tool = RegulogRegulationRetriever()
        mock_result = [
            MagicMock(
                id="COBS_9_2_1R",
                title="Suitability",
                text="...",
                domain="fs",
                rule_type="c",
                authority="FCA",
                relevance_score=0.95,
            ),
        ]
        monkeypatch.setattr(tool._search_tool, "search", AsyncMock(return_value=mock_result))

        result = await tool(query="suitability rules", top_k=3)
        assert result == [
            {
                "id": "COBS_9_2_1R",
                "title": "Suitability",
                "text": "...",
                "domain": "fs",
                "rule_type": "c",
                "authority": "FCA",
                "relevance_score": 0.95,
            },
        ]

    def test_as_tool_name(self):
        assert RegulogRegulationRetriever().as_tool().name == "regulog_regulation_retriever"


class TestRegulogOutputGuard:
    """Test RegulogOutputGuard."""

    @pytest.mark.asyncio
    async def test_tripwire_on_blocked_output(self, regulations, e2e):
        gate = ComplianceGate(regulations=regulations, client_profile=e2e.NOVICE)
        guard = RegulogOutputGuard(gate)
        result = await guard(
            None, None, "Recommend buying £50,000 of Bitcoin for the client"
        )
        assert result.tripwire_triggered is True
        e2e.assert_blocked_payload(result.output_info)
        e2e.assert_blocked_text(result.output_info["verdict_text"])
        e2e.assert_blocked_payload(gate.decisions[-1])

    @pytest.mark.asyncio
    async def test_releases_string_output(self, regulations, e2e):
        gate = ComplianceGate(regulations=regulations, client_profile=e2e.EXPERIENCED)
        guard = RegulogOutputGuard(gate)
        output = "Recommend buying £15,000 of a global equity index fund for the client"
        result = await guard(None, None, output)
        assert result.tripwire_triggered is False
        assert gate.decisions[-1]["verdict"] == "released"

    @pytest.mark.asyncio
    async def test_describe_typed_output(self, regulations, e2e):
        class Recommendation(BaseModel):
            product: str
            amount: int

        gate = ComplianceGate(regulations=regulations, client_profile=e2e.NOVICE)
        guard = RegulogOutputGuard(
            gate,
            describe=lambda r: f"Recommend buying £{r.amount:,} of {r.product} for the client",
        )
        blocked = await guard(None, None, Recommendation(product="Bitcoin", amount=50000))
        assert blocked.tripwire_triggered is True
        e2e.assert_blocked_payload(gate.decisions[-1])

        gate.client_profile = e2e.EXPERIENCED
        released = await guard(
            None,
            None,
            Recommendation(product="a global equity index fund", amount=15000),
        )
        assert released.tripwire_triggered is False
        assert gate.decisions[-1]["verdict"] == "released"

    @pytest.mark.asyncio
    async def test_uses_scenario_and_profile_from_output(self, regulations, e2e):
        class Recommendation(BaseModel):
            scenario: str
            client_profile: dict

        gate = ComplianceGate(regulations=regulations)
        guard = RegulogOutputGuard(gate)
        result = await guard(
            None,
            None,
            Recommendation(
                scenario="Recommend buying £50,000 of Bitcoin for the client",
                client_profile=e2e.NOVICE,
            ),
        )
        assert result.tripwire_triggered is True
        e2e.assert_blocked_payload(gate.decisions[-1])

    @pytest.mark.asyncio
    async def test_describe_error_fails_closed(self, regulations, e2e):
        def bad_describe(output):
            raise RuntimeError("describe boom")

        gate = ComplianceGate(regulations=regulations, client_profile=e2e.EXPERIENCED)
        guard = RegulogOutputGuard(gate, describe=bad_describe)
        result = await guard(None, None, "anything")
        assert result.tripwire_triggered is True
        assert "ESCALATED" in result.output_info["verdict_text"]
        assert "describe boom" in result.output_info["verdict_text"]
        assert gate.decisions[-1]["compliant"] is False

    @pytest.mark.asyncio
    async def test_verifier_error_fails_closed(self, e2e):
        gate = ComplianceGate(verifier=e2e.FailingVerifier(), regulations=[])
        guard = RegulogOutputGuard(gate)
        result = await guard(
            None,
            None,
            "Buy £15,000 of a global equity index fund for the client",
        )
        assert result.tripwire_triggered is True
        assert "ESCALATED" in result.output_info["verdict_text"]
        assert "rule engine unavailable" in result.output_info["verdict_text"]
        assert gate.decisions[-1]["compliant"] is False

    def test_as_guardrail(self):
        guardrail = RegulogOutputGuard().as_guardrail()
        assert guardrail.guardrail_function is not None


def test_compliance_tools_returns_both_tools(regulations):
    tools = compliance_tools(regulations=regulations)
    assert [tool.name for tool in tools] == [
        "regulog_regulation_retriever",
        "regulog_compliance",
    ]
