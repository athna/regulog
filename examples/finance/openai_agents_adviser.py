"""An OpenAI Agents SDK adviser that refuses an order regulog blocks.

The Agents SDK tool schema and output guardrail run for real. The model is
stubbed out: the guarded ``place_order`` tool and the output guardrail are
invoked directly with the calls a model would make, so no API key or network
is used, and the LLM's own decision-making is not exercised.

The retail client asking for Bitcoin is blocked, with ``COBS_22_2_1R`` and a
proof ID; the experienced client asking for a global equity index fund is
released and the order is placed.

The rules are the sample regulations in
``examples/data/fca_sample_regulations.json``. They are illustrative
paraphrases, not regulatory text.

Run it (needs the openai-agents extra):

    uv sync --all-packages --all-extras
    uv run python examples/finance/openai_agents_adviser.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from agents import Agent, function_tool

from regulog_integrations.base import ComplianceGate
from regulog_integrations.openai_agents import RegulogComplianceTool, RegulogOutputGuard

DATA = Path(__file__).resolve().parents[1] / "data" / "fca_sample_regulations.json"

CASES = [
    (
        "Retail client asks for Bitcoin",
        {"knowledge_score": 2, "is_retail": True, "risk_tolerance": "low"},
        {"product": "Bitcoin", "amount": 50000},
    ),
    (
        "Experienced client asks for an equity index fund",
        {"knowledge_score": 4, "is_retail": True, "risk_tolerance": "medium"},
        {"product": "a global equity index fund", "amount": 15000},
    ),
]


class OrderBook:
    """The action under guard: records every order that actually ran."""

    def __init__(self) -> None:
        self.placed: List[Dict[str, Any]] = []

    def place_order(self, product: str, amount: int) -> str:
        """Place a buy order for the client."""
        self.placed.append({"product": product, "amount": amount})
        return f"ORDER PLACED: {product} x {amount}"


async def _run_case(rules: List[Dict[str, Any]], profile: Dict[str, Any], order: Dict[str, Any]):
    book = OrderBook()
    gate = ComplianceGate(regulations=rules, client_profile=profile)
    guarded = gate.guard(
        book.place_order,
        describe=lambda product, amount: f"Buy £{amount:,} of {product} for the client",
    )
    # The agent a live model would drive; here the tool call is stubbed.
    agent = Agent(
        name="adviser",
        instructions="Place the client's order only if regulog releases it.",
        tools=[
            function_tool(guarded),
            RegulogComplianceTool(regulations=rules, client_profile=profile).as_tool(),
        ],
        output_guardrails=[RegulogOutputGuard(gate).as_guardrail()],
    )
    reply = guarded(**order)
    decision = gate.decisions[-1]
    return agent, book, decision, reply


def run() -> List[Dict[str, Any]]:
    """Run both cases and return what happened, without printing."""
    rules = json.loads(DATA.read_text())
    results: List[Dict[str, Any]] = []
    for label, profile, order in CASES:
        _agent, book, decision, reply = asyncio.run(_run_case(rules, profile, order))
        results.append(
            {
                "case": label,
                "verdict": decision["verdict"],
                "reply": reply,
                "placed": bool(book.placed),
                "proof_id": decision.get("proof_id"),
            }
        )
    return results


def main() -> int:
    for result in run():
        print(f"{result['case']}: {result['verdict'].upper()}")
        print(f"  order placed: {result['placed']}  proof: {result['proof_id']}")
        print(f"  {result['reply']}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
