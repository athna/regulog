# OpenAI Agents SDK

> regulog as OpenAI Agents SDK `function_tool`s and an output guardrail. Give the agent the verifier and the regulation retriever as tools, guard an action with `ComplianceGate`, and check the agent's final output before it is returned.

The snippets on this page run in order from the repo root (they are executed by `tests/test_docs.py`), with no API key: the model is stubbed out and the tools and guardrail are invoked directly. See [`examples/finance/openai_agents_adviser.py`](https://github.com/esploro-group/regulog/blob/main/examples/finance/openai_agents_adviser.py) for a complete offline finance example: a retail Bitcoin order is blocked and an experienced client's index-fund order is released.

---

## Install

From a regulog source checkout with [uv](https://docs.astral.sh/uv/) installed,
run this at the repository root (regulog is not on PyPI):

```bash
uv sync --frozen --package regulog-integrations --extra openai-agents
```

Run scripts with `uv run --no-sync python your_script.py`. Gates and verification
with supplied rules do not need retrieval. For the retrieval examples below, use:

```bash
uv sync --frozen --package regulog-integrations --extra openai-agents --extra search
```

Tested against `openai-agents` 0.30.0, the lowest version in the extra's range; older versions are not tested.

The `search` extra installs `regulog-search` and its ML dependencies. A custom
`search_tool` can be supplied without it. See [installation options](../getting-started/installation.md).

Source: [`regulog_integrations/openai_agents.py`](https://github.com/esploro-group/regulog/blob/main/packages/regulog-integrations/src/regulog_integrations/openai_agents.py).

---

## Guard an action tool

Wrap the function that acts with `ComplianceGate`, then hand it to the Agents
SDK's `function_tool`. The wrapped function keeps its name, docstring and typed
signature, so the SDK builds the tool schema from it. The action only runs when
regulog releases the call; otherwise the tool returns the verdict, citing the
rule that fired and the proof ID, so the agent sees why.

```python
import json
from agents import Agent, function_tool
from regulog_integrations.base import ComplianceGate

rules = json.load(open("examples/data/fca_sample_regulations.json"))
gate = ComplianceGate(regulations=rules, client_profile={"knowledge_score": 2, "is_retail": True})

def place_order(product: str, amount: int) -> str:
    """Place a buy order for the client."""
    return f"order placed: {product} x {amount}"

guarded_order = gate.guard(
    place_order, describe=lambda product, amount: f"Buy £{amount:,} of {product}"
)
print(guarded_order("Bitcoin", 50000))
```

```text
Action 'place_order' was not run.
BLOCKED: regulog found a violation.
  - [COBS_22_2_1R] Violation: violation_crypto(CLIENT)
Proof ID: REGULOG-...
```

An unknown product or a verifier error also stops the action (`ESCALATED: ...`).
Pass `on_block="raise"` to `ComplianceGate` to raise `ComplianceBlocked` instead.

## Check a scenario: `RegulogComplianceTool`

`RegulogComplianceTool` is a tool the model can call. It returns the shared
result dict; it never raises (a verifier error gives `escalated`). Call
`as_tool()` to get the `FunctionTool` to put in `Agent(tools=[...])`; the model
sees the verdict as JSON text.

```python
from regulog_integrations.openai_agents import RegulogComplianceTool

tool = RegulogComplianceTool(regulations=rules)
result = await tool(
    scenario="I want to invest £50,000 in Bitcoin",
    client_profile={"knowledge_score": 2, "is_retail": True},
)
print(result["verdict"], result["regulations_cited"], result["proof_id"])

check_tool = RegulogComplianceTool(regulations=rules).as_tool()
print(check_tool.name)
```

| | |
| --- | --- |
| `name` | `"regulog_compliance"` |
| Arguments the model sees | `scenario: str`, `client_profile: {knowledge_score, liquid_assets, age, risk_tolerance, is_retail}` |
| Constructor | `RegulogComplianceTool(verifier=None, regulations=None, client_profile=None)` |
| Returns | the result dict: `compliant`, `verdict` (`released` / `blocked` / `escalated`), `violations` (each with `regulation_ids`), `regulations_cited`, `regulations_considered`, `escalation_reasons`, `proof_id`, ... |

The rules come from you, not the model: pass `regulations=` or a `verifier`
wired to a search tool. `client_profile=` pins the profile. With no rules the
verdict is `escalated` (fail closed), and a verifier error returns `escalated`
with the error in `escalation_reasons`. To call it without going through the
Agents SDK, `await tool(scenario, client_profile)` or
`await tool.averify(scenario, client_profile)`.

## Guard the final output: `RegulogOutputGuard`

`RegulogOutputGuard` is an Agents SDK output guardrail. When the agent's output
is not released the tripwire triggers, so the run raises
`OutputGuardrailTripwireTriggered` and a non-compliant output is never returned.
The verdict payload is the guardrail's `output_info`. Every check is recorded in
`gate.decisions`; an error while describing or checking the output fails closed.

```python
from regulog_integrations.openai_agents import RegulogOutputGuard

guard = RegulogOutputGuard(gate)
blocked = await guard(None, None, "Recommend buying £50,000 of Bitcoin for the client")
print(blocked.tripwire_triggered, blocked.output_info["verdict"])

agent = Agent(
    name="adviser",
    instructions="Place the client's order only if regulog releases it.",
    tools=[function_tool(guarded_order), check_tool],
    output_guardrails=[guard.as_guardrail()],
)
print(agent.name, [t.name for t in agent.tools])
```

Without `describe=`, a string output is verified as-is, an output with a
`scenario` attribute uses that, and any other value is rendered as JSON
(Pydantic models) or `str(output)`. The client profile is the gate's pinned
profile, else a `client_profile` on the output (dict or attribute) when present.

## Search regulations: `RegulogRegulationRetriever`

`RegulogRegulationRetriever` wraps `ZVectorSearchTool` as a `FunctionTool` named
`regulog_regulation_retriever`. `compliance_tools(...)` returns both tools at once.

```python
from regulog_search import ZVectorSearchTool
from regulog_integrations.openai_agents import RegulogRegulationRetriever, compliance_tools

search = ZVectorSearchTool()
search.load_regulations(rules)
retriever = RegulogRegulationRetriever(search_tool=search)
print([r["id"] for r in await retriever("crypto promotion", top_k=3)])
print([t.name for t in compliance_tools(regulations=rules)])
```

- `RegulogRegulationRetriever` (`regulog_regulation_retriever`): `query`, `top_k` → list of `{id, title, text, domain, rule_type, authority, relevance_score}`.
- `compliance_tools(search_tool=None, verifier=None, regulations=None, client_profile=None)`: the retriever and compliance tools as a list of `FunctionTool`s.

## Use them in an agent

<!-- doctest: live-llm -->
```python
from agents import Runner

live_agent = Agent(
    name="adviser",
    instructions="Place the client's order only if regulog releases it.",
    tools=[function_tool(guarded_order), check_tool],
    output_guardrails=[guard.as_guardrail()],
)
result = Runner.run_sync(live_agent, "Buy Bitcoin for my client.")
print(result.final_output)
```

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ImportError: OpenAI Agents SDK is not installed` | Extra not installed. | `uv sync --frozen --package regulog-integrations --extra openai-agents` |
| Every verdict is `escalated` | No rules reached the verifier. | Pass `regulations=` or a verifier with a loaded search tool. |
| The run raises `OutputGuardrailTripwireTriggered` | The output guardrail blocked the final output. | That is fail-closed; read the verdict in the exception's guardrail output and retry with a compliant recommendation. |
| The agent never calls the tool | The model ignored it. | Guard the action itself with `ComplianceGate`: then the action cannot run unchecked, whatever the model does. |

## Tests

```bash
uv run pytest packages/regulog-integrations/tests/test_e2e_openai_agents.py packages/regulog-integrations/tests/test_openai_agents_adapter.py
```
