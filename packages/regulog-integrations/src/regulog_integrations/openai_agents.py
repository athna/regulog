"""OpenAI Agents SDK integration for regulog.

OpenAI Agents SDK agents take ``function_tool`` tools and input/output
guardrails. This adapter exposes regulog in that shape:

* :class:`RegulogComplianceTool` verifies a proposed action and returns the
  shared result dict; ``as_tool()`` returns it as an Agents SDK
  ``FunctionTool`` (the model sees the verdict as JSON text).
* :class:`RegulogRegulationRetriever` retrieves regulations as a
  ``FunctionTool``.
* :class:`RegulogOutputGuard` is an output guardrail
  (``Agent(..., output_guardrails=[guard.as_guardrail()])``): when the
  agent's output is not released the guardrail tripwire triggers, so the run
  raises ``OutputGuardrailTripwireTriggered`` instead of returning the
  output.
* Action tools are guarded with
  :class:`regulog_integrations.base.ComplianceGate`: ``gate.guard(fn)``
  keeps the function's typed signature, so the Agents SDK builds its schema
  from it and the action only runs when regulog releases the call.

From the regulog checkout root: ``uv sync --frozen --package regulog-integrations --extra openai-agents`` (Python 3.10+).
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Mapping, Optional

from pydantic import BaseModel

from regulog_core import ComplianceVerifier
from regulog_integrations._search import SearchTool, default_search_tool
from regulog_integrations.base import (
    BaseRegulogTool,
    ComplianceGate,
    error_payload,
    format_verdict,
    verify_payload,
)

try:
    from agents import GuardrailFunctionOutput, OutputGuardrail, function_tool

    OPENAI_AGENTS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when the extra is absent
    GuardrailFunctionOutput = None
    OutputGuardrail = None
    function_tool = None
    OPENAI_AGENTS_AVAILABLE = False

_INSTALL_HINT = (
    "OpenAI Agents SDK is not installed. From the regulog checkout root, run: "
    "uv sync --frozen --package regulog-integrations --extra openai-agents"
)


class ClientProfileInput(BaseModel):
    """Client facts the model may supply; unset fields take regulog defaults."""

    knowledge_score: Optional[int] = None
    liquid_assets: Optional[float] = None
    age: Optional[int] = None
    risk_tolerance: Optional[str] = None
    is_retail: Optional[bool] = None


def _profile_dict(
    profile: Optional[Any],
) -> Optional[Dict[str, Any]]:
    if profile is None:
        return None
    if isinstance(profile, BaseModel):
        return profile.model_dump(exclude_none=True)
    return dict(profile)


class RegulogComplianceTool(BaseRegulogTool):
    """Agents SDK tool that verifies a scenario and returns the result dict.

    The model supplies ``scenario`` and ``client_profile``. The rules come
    from the operator: pass ``regulations=`` (a list of ``{id, text}``), or a
    ``verifier`` wired to a search tool. ``client_profile=`` pins the profile
    so the model cannot change it. ``as_tool()`` returns the ``FunctionTool``
    to put in ``Agent(..., tools=[...])``.
    """

    name = "regulog_compliance"
    description = (
        "Verify whether a proposed investment action is compliant with regulations. "
        "Pass 'scenario' (str) and 'client_profile' (knowledge_score, liquid_assets, "
        "age, risk_tolerance, is_retail). Act only if the result's 'compliant' is "
        "true; 'verdict' is released, blocked or escalated, and 'proof_id' "
        "identifies the proof."
    )

    def __init__(
        self,
        verifier: Optional[ComplianceVerifier] = None,
        regulations: Optional[List[Any]] = None,
        client_profile: Optional[Mapping[str, Any]] = None,
    ):
        if not OPENAI_AGENTS_AVAILABLE:
            raise ImportError(_INSTALL_HINT)
        super().__init__(self.name, self.description)
        self._verifier = verifier or ComplianceVerifier()
        self._regulations = regulations
        self._pinned_profile = client_profile

    async def averify(
        self,
        scenario: str,
        client_profile: Optional[Any] = None,
        regulations: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Verify directly (not through the Agents SDK); never raises.

        ``regulations`` overrides the tool's own rule set for this call.
        """
        profile = self._pinned_profile if self._pinned_profile is not None else client_profile
        regs = regulations if regulations is not None else self._regulations
        return await verify_payload(self._verifier, scenario, _profile_dict(profile), regs)

    async def _tool(
        self,
        scenario: str,
        client_profile: Optional[ClientProfileInput] = None,
    ) -> str:
        """Verify a proposed action.

        Args:
            scenario: The proposed action or recommendation, in plain words.
            client_profile: Client facts: knowledge_score (1-5), liquid_assets, age,
                risk_tolerance (low/medium/high), is_retail (bool).
        """
        return json.dumps(await self.averify(scenario, client_profile))

    async def _arun(
        self,
        scenario: str,
        client_profile: Optional[Any] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        return await self.averify(scenario, client_profile)

    async def __call__(
        self,
        scenario: str,
        client_profile: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Verify ``scenario``; use :meth:`as_tool` to pass the tool to an agent."""
        return await self.averify(scenario, client_profile)

    def as_tool(self) -> Any:
        """Return an Agents SDK ``FunctionTool`` for this verifier."""
        # strict_mode=False: client_profile/top_k are optional with defaults,
        # which strict schemas would otherwise make required-but-nullable.
        return function_tool(
            self._tool,
            name_override=self.name,
            description_override=self.description,
            strict_mode=False,
        )


class RegulogRegulationRetriever(BaseRegulogTool):
    """Agents SDK tool that retrieves relevant regulations for a query."""

    name = "regulog_regulation_retriever"
    description = (
        "Retrieve relevant financial regulations for a given query. "
        "Pass 'query' (str) and optionally 'top_k' (int, default 5)."
    )

    def __init__(self, search_tool: Optional[SearchTool] = None):
        if not OPENAI_AGENTS_AVAILABLE:
            raise ImportError(_INSTALL_HINT)
        super().__init__(self.name, self.description)
        self._search_tool = search_tool or default_search_tool("openai-agents")

    async def _arun(
        self,
        query: str,
        top_k: int = 5,
        **_: Any,
    ) -> List[Dict[str, Any]]:
        results = await self._search_tool.search(query, top_k=top_k)
        return [
            {
                "id": r.id,
                "title": r.title,
                "text": r.text,
                "domain": r.domain,
                "rule_type": r.rule_type,
                "authority": r.authority,
                "relevance_score": r.relevance_score,
            }
            for r in results
        ]

    async def _tool(self, query: str, top_k: int = 5) -> str:
        """Search financial regulations.

        Args:
            query: What to search the regulations for.
            top_k: How many regulations to return.
        """
        return json.dumps(await self._arun(query, top_k=top_k))

    async def __call__(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve regulations; use :meth:`as_tool` to pass the tool to an agent."""
        return await self._arun(query, top_k=top_k)

    def as_tool(self) -> Any:
        """Return an Agents SDK ``FunctionTool`` for this retriever."""
        # strict_mode=False: client_profile/top_k are optional with defaults,
        # which strict schemas would otherwise make required-but-nullable.
        return function_tool(
            self._tool,
            name_override=self.name,
            description_override=self.description,
            strict_mode=False,
        )


class RegulogOutputGuard:
    """Agents SDK output guardrail that checks the agent's final output.

    Register it with ``Agent(..., output_guardrails=[guard.as_guardrail()])``.
    The scenario comes from ``describe(output)``; without it, a string output
    is verified as-is, an output with a ``scenario`` attribute uses that, and
    any other value is rendered as JSON (Pydantic models) or ``str(output)``.

    When regulog does not release the output the tripwire triggers with the
    verdict payload as ``output_info``, so the run raises
    ``OutputGuardrailTripwireTriggered`` and a non-compliant output is never
    returned. The guard fails closed: an error while describing or checking
    the output also triggers the tripwire. Every check is recorded in
    ``gate.decisions``. The client profile is the gate's pinned profile,
    else a ``client_profile`` on the output (dict or attribute) when present.
    """

    def __init__(
        self,
        gate: Optional[ComplianceGate] = None,
        describe: Optional[Callable[[Any], str]] = None,
    ):
        if not OPENAI_AGENTS_AVAILABLE:
            raise ImportError(_INSTALL_HINT)
        self.gate = gate or ComplianceGate()
        self.describe = describe

    def _scenario(self, output: Any) -> str:
        if self.describe is not None:
            return self.describe(output)
        if isinstance(output, str):
            return output
        scenario = getattr(output, "scenario", None)
        if isinstance(scenario, str):
            return scenario
        if isinstance(output, BaseModel):
            return output.model_dump_json()
        return str(output)

    @staticmethod
    def _profile(output: Any) -> Any:
        if isinstance(output, dict):
            return output.get("client_profile")
        return getattr(output, "client_profile", None)

    async def __call__(self, ctx: Any, agent: Any, output: Any) -> Any:
        """Guardrail function: tripwire unless regulog releases ``output``."""
        try:
            scenario = self._scenario(output)
            payload = await self.gate.acheck(scenario, _profile_dict(self._profile(output)))
        except Exception as exc:  # fail closed
            payload = error_payload(f"could not check the output: {exc}")
            self.gate.decisions.append({"scenario": None, **payload})
        released = payload.get("compliant") is True and payload.get("verdict") == "released"
        return GuardrailFunctionOutput(
            output_info={**payload, "verdict_text": format_verdict(payload)},
            tripwire_triggered=not released,
        )

    def as_guardrail(self) -> Any:
        """Return an Agents SDK ``OutputGuardrail`` for this guard."""
        return OutputGuardrail(guardrail_function=self)


def compliance_tools(
    search_tool: Optional[SearchTool] = None,
    verifier: Optional[ComplianceVerifier] = None,
    regulations: Optional[List[Any]] = None,
    client_profile: Optional[Mapping[str, Any]] = None,
) -> List[Any]:
    """Return the retrieval and compliance tools as Agents SDK ``FunctionTool``s.

    ``regulations`` fixes the rule set for the compliance tool; otherwise the
    verifier (by default wired to ``search_tool``) retrieves rules, and a
    retrieval miss fails closed. ``client_profile`` pins the profile.
    """
    if not OPENAI_AGENTS_AVAILABLE:
        raise ImportError(_INSTALL_HINT)
    search = search_tool or getattr(verifier, "search_tool", None) or default_search_tool(
        "openai-agents"
    )
    return [
        RegulogRegulationRetriever(search_tool=search).as_tool(),
        RegulogComplianceTool(
            verifier=verifier or ComplianceVerifier(search_tool=search),
            regulations=regulations,
            client_profile=client_profile,
        ).as_tool(),
    ]


__all__ = [
    "ClientProfileInput",
    "RegulogComplianceTool",
    "RegulogOutputGuard",
    "RegulogRegulationRetriever",
    "compliance_tools",
]
