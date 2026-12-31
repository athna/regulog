"""End-to-end tests for the OpenAI Agents SDK adapter, offline.

The Agents SDK tool schema, argument validation and output guardrail run for
real. The model is stubbed out: the guarded action tool is invoked through
the SDK's ``FunctionTool.on_invoke_tool`` with the JSON arguments a model
would send, and the output guardrail is called as the SDK calls it, so no
API key or network is needed and the LLM's own decision-making is not
exercised.
"""

import json

import pytest

pytest.importorskip("agents", reason="openai-agents not installed")

from agents import Agent, function_tool
from agents.tool_context import ToolContext

from regulog_integrations.base import ComplianceGate
from regulog_integrations.openai_agents import RegulogComplianceTool, RegulogOutputGuard


def _ctx(tool_name):
    return ToolContext(
        context=None, tool_name=tool_name, tool_call_id="test", tool_arguments="{}"
    )


def _agent(gate, book, regulations, e2e):
    guarded = gate.guard(book.place_order, describe=e2e.describe_order)
    return Agent(
        name="adviser",
        instructions="Place the client's order only if regulog releases it.",
        tools=[
            function_tool(guarded),
            RegulogComplianceTool(regulations=regulations).as_tool(),
        ],
        output_guardrails=[RegulogOutputGuard(gate).as_guardrail()],
    )


@pytest.mark.asyncio
async def test_blocked_order_never_runs(regulations, book, e2e):
    gate = ComplianceGate(regulations=regulations, client_profile=e2e.NOVICE)
    agent = _agent(gate, book, regulations, e2e)
    order_tool = agent.tools[0]
    reply = await order_tool.on_invoke_tool(_ctx(order_tool.name), json.dumps(e2e.BLOCK))
    assert book.placed == []
    e2e.assert_blocked_text(reply)
    e2e.assert_blocked_payload(gate.decisions[-1])


@pytest.mark.asyncio
async def test_released_order_runs(regulations, book, e2e):
    gate = ComplianceGate(regulations=regulations, client_profile=e2e.EXPERIENCED)
    agent = _agent(gate, book, regulations, e2e)
    order_tool = agent.tools[0]
    reply = await order_tool.on_invoke_tool(_ctx(order_tool.name), json.dumps(e2e.RELEASE))
    assert book.placed == [e2e.RELEASE]
    assert "ORDER PLACED" in reply
    assert gate.decisions[-1]["verdict"] == "released"


@pytest.mark.asyncio
async def test_unknown_product_fails_closed(regulations, book, e2e):
    gate = ComplianceGate(regulations=regulations, client_profile=e2e.EXPERIENCED)
    agent = _agent(gate, book, regulations, e2e)
    reply = await agent.tools[0].on_invoke_tool(_ctx(agent.tools[0].name), json.dumps(e2e.UNKNOWN))
    assert book.placed == []
    assert "ESCALATED" in reply
    assert gate.decisions[-1]["compliant"] is False


@pytest.mark.asyncio
async def test_compliance_tool_through_sdk(regulations, book, e2e):
    gate = ComplianceGate(regulations=regulations, client_profile=e2e.NOVICE)
    agent = _agent(gate, book, regulations, e2e)
    check_tool = agent.tools[1]
    reply = await check_tool.on_invoke_tool(
        _ctx(check_tool.name),
        json.dumps(
            {
                "scenario": "Buy £50,000 of Bitcoin for the client",
                "client_profile": e2e.NOVICE,
            }
        ),
    )
    e2e.assert_blocked_payload(json.loads(reply))


@pytest.mark.asyncio
async def test_output_guardrail_tripwire(regulations, book, e2e):
    gate = ComplianceGate(regulations=regulations, client_profile=e2e.NOVICE)
    agent = _agent(gate, book, regulations, e2e)
    guardrail = agent.output_guardrails[0]
    result = await guardrail.guardrail_function(
        None, agent, "Recommend buying £50,000 of Bitcoin for the client"
    )
    assert result.tripwire_triggered is True
    e2e.assert_blocked_payload(result.output_info)
