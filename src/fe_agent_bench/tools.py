"""The three tools the agent may call, as Claude Agent SDK tool definitions.

Each tool closes over one :class:`~fe_agent_bench.environment.Environment`, which
is the single source of mutable state. The SDK layer stays thin: it does schema
validation and transport, and nothing else.
"""

from __future__ import annotations

import json
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from .environment import BudgetExhausted, Environment

SERVER_NAME = "fe_bench"

#: Tool names as the model sees them once the SDK namespaces them.
TOOL_NAMES = [
    f"mcp__{SERVER_NAME}__list_candidate_mutations",
    f"mcp__{SERVER_NAME}__run_fe_calculation",
    f"mcp__{SERVER_NAME}__submit_answer",
]

#: The optional fourth tool, enabled only in the "with structure" condition.
STRUCTURE_TOOL_NAME = f"mcp__{SERVER_NAME}__get_structural_features"


def tool_names(include_structure: bool = False) -> list[str]:
    """Return the tool names available in a condition.

    Parameters
    ----------
    include_structure : bool, optional
        Whether the free structure tool is enabled.

    Returns
    -------
    list of str
        Namespaced tool names.
    """
    return TOOL_NAMES + ([STRUCTURE_TOOL_NAME] if include_structure else [])


def _ok(payload: dict[str, Any]) -> dict[str, Any]:
    """Wrap a successful payload in the SDK's content format."""
    return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def _err(message: str) -> dict[str, Any]:
    """Wrap an error message in the SDK's content format.

    Errors are returned to the model rather than raised, so that a bad call
    costs a turn and is visible in the trajectory instead of ending the episode.
    """
    return {
        "content": [{"type": "text", "text": json.dumps({"error": message})}],
        "is_error": True,
    }


def build_tools(env: Environment, include_structure: bool = False) -> list[Any]:
    """Create SDK tool definitions bound to ``env``.

    Parameters
    ----------
    env : Environment
        Episode state. Holds no experimental values, so no tool defined here
        can reach one.
    include_structure : bool, optional
        Add the free ``get_structural_features`` tool. Off by default, so the
        two experimental conditions differ in exactly this one tool.

    Returns
    -------
    list
        Three ``SdkMcpTool`` objects, or four with the structure tool last.
    """

    @tool(
        "list_candidate_mutations",
        "List every candidate mutation with its antibody, position, wild-type "
        "residue and residue class. Free: costs no budget.",
        {},
    )
    async def list_candidate_mutations(args: dict[str, Any]) -> dict[str, Any]:
        candidates = env.list_candidates()
        return _ok(
            {
                "candidates": candidates,
                "n_candidates": len(candidates),
                "budget_remaining": env.remaining_budget,
            }
        )

    @tool(
        "run_fe_calculation",
        "Run a free-energy calculation for one mutation and return its ddG "
        "estimate, the uncertainty on that estimate, and whether it converged. "
        "Costs n_trials of budget: 5 trials gives the precise estimate, fewer "
        "trials cost less and return a noisier one.",
        {"mutation_id": str, "n_trials": int},
    )
    async def run_fe_calculation(args: dict[str, Any]) -> dict[str, Any]:
        mutation_id = args.get("mutation_id")
        n_trials = args.get("n_trials", 5)
        try:
            result = env.run_calculation(str(mutation_id), int(n_trials))
        except (KeyError, ValueError, TypeError, BudgetExhausted) as exc:
            error = f"{type(exc).__name__}: {exc}"
            env.log_rejected("run_fe_calculation", dict(args), error)
            return _err(error)
        payload = result.as_dict()
        payload["budget_remaining"] = env.remaining_budget
        return _ok(payload)

    @tool(
        "submit_answer",
        "End the episode. Submit the candidate mutations ranked by how strongly "
        "you believe each one weakens binding, most confident first, with your "
        "reasoning.",
        {"ranked_mutation_ids": list, "rationale": str},
    )
    async def submit_answer(args: dict[str, Any]) -> dict[str, Any]:
        ranked = args.get("ranked_mutation_ids") or []
        rationale = str(args.get("rationale", ""))
        try:
            ack = env.submit([str(m) for m in ranked], rationale)
        except (KeyError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            env.log_rejected("submit_answer", dict(args), error)
            return _err(error)
        return _ok(ack)

    tools = [list_candidate_mutations, run_fe_calculation, submit_answer]
    if not include_structure:
        return tools

    @tool(
        "get_structural_features",
        "Free structural information about the antibody-antigen interface, from a "
        "structural model: burial (0 to 1; higher means more of the residue is "
        "buried when the complex forms) and n_contacts (how many antigen residues "
        "it touches). Costs no budget and never uses any free-energy result. "
        "Pass a mutation_id for one mutation, or the string \"all\" to get every "
        "candidate in a single call. Useful for deciding which mutations to "
        "measure first. These are structural descriptors, not free-energy "
        "estimates.",
        {"mutation_id": str},
    )
    async def get_structural_features(args: dict[str, Any]) -> dict[str, Any]:
        requested = str(args.get("mutation_id"))
        ids = list(env.replay) if requested == "all" else [requested]
        served: list[dict[str, Any]] = []
        missing: list[str] = []
        for mutation_id in ids:
            try:
                served.append(env.get_structure(mutation_id))
            except (KeyError, LookupError) as exc:
                if requested != "all":
                    error = f"{type(exc).__name__}: {exc}"
                    env.log_rejected("get_structural_features", dict(args), error)
                    return _err(error)
                missing.append(mutation_id)
        if requested != "all":
            return _ok(served[0])
        if not served:
            error = "LookupError: no structural features available in this dataset"
            env.log_rejected("get_structural_features", dict(args), error)
            return _err(error)
        return _ok({"features": served, "no_structure": missing})

    return tools + [get_structural_features]


def build_server(env: Environment, include_structure: bool = False) -> Any:
    """Create an in-process SDK MCP server exposing the tools for ``env``.

    Parameters
    ----------
    env : Environment
        Episode state to bind the tools to.
    include_structure : bool, optional
        Enable the free structure tool.

    Returns
    -------
    McpSdkServerConfig
        Server config to pass to ``ClaudeAgentOptions(mcp_servers=...)``.
    """
    return create_sdk_mcp_server(
        name=SERVER_NAME, tools=build_tools(env, include_structure)
    )
