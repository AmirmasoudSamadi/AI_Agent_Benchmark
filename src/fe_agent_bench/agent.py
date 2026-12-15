"""The agent policy: a Claude Agent SDK loop over the three benchmark tools.

The SDK owns the conversation loop and tool dispatch. This module owns the
episode: it builds the environment, registers the tools against it, bounds the
run, and writes the trajectory to disk. The environment remains the single
source of mutable state, so swapping the SDK layer out for another one does not
touch the benchmark.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    query,
)

from .environment import Environment, make_environment
from .tools import SERVER_NAME, build_server, tool_names

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "raw"

#: Cheap model for development runs. Use a frontier model for reported numbers.
DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT = """\
You are running a mutation-screening campaign on an antibody-antigen complex.

Your goal is to identify which mutations most weaken binding, measured as a large
positive ddG in kcal/mol.

You have a budget measured in calculation trials. Every call to run_fe_calculation
spends n_trials of that budget. A 5-trial call returns the precise estimate; a
1-trial call costs a fifth as much and returns a noisier one, with a wider
reported uncertainty and possibly a convergence flag of false. You decide how to
divide a fixed budget between breadth and precision.

Every result carries a value, an uncertainty, and a convergence flag. Treat the
uncertainty as real: a large ddG with a large uncertainty is weaker evidence than
a smaller one measured precisely, and a non-converged result may be unreliable.

When your budget is spent or further calculation would not change your answer,
call submit_answer with the candidates ranked by how strongly you believe each
weakens binding, most confident first. Rank at least five. Submitting is what
ends the episode; do not stop without it.
"""

#: Added to the system prompt only in the with-structure condition. Version 1 of
#: the structure condition had no such text, and the model almost never used the
#: tool (1 episode of 20). Version 2 says the tool exists and how it may help.
STRUCTURE_ADDENDUM = """\

You also have get_structural_features, a free tool (it costs no budget) that
describes the structure of the complex: how buried each mutated residue is and how
many antigen residues it touches, from a structural model. Buried residues often
matter more for binding, so this can help you decide which mutations to measure
first and how to divide your budget. Treat it as a hint to test, not an answer:
it is not a free-energy estimate, so confirm with calculations. Pass "all" as the
mutation_id to get every candidate's features in one call; some candidates may
have no structure and are listed as such.
"""

#: Prompt version recorded with every run. v1: original. v2: structure condition
#: gains STRUCTURE_ADDENDUM and the batch "all" option; the no-structure prompt
#: is unchanged.
PROMPT_VERSION = "v2"


def system_prompt(use_structure: bool) -> str:
    """Return the system prompt for a condition.

    Parameters
    ----------
    use_structure : bool
        Whether the free structure tool is available.

    Returns
    -------
    str
        The base prompt, plus :data:`STRUCTURE_ADDENDUM` when structure is on.
    """
    return SYSTEM_PROMPT + (STRUCTURE_ADDENDUM if use_structure else "")


USER_PROMPT = """\
You have a budget of {budget} calculation trials across {n_candidates} candidate
mutations.

Start by listing the candidates, then spend the budget as you see fit, then submit
your ranking. Explain your allocation strategy in the rationale.
"""


def _gate_for(allowed: list[str]) -> Any:
    """Build a permission callback that allows exactly ``allowed`` tools.

    The episode needs no filesystem, shell or network access: every tool it may
    call is an in-process function over the replay cache. Denying everything
    else keeps the run sandboxed to the benchmark. The allowed set depends on
    the experimental condition, so the callback is built per episode.

    Parameters
    ----------
    allowed : list of str
        Namespaced tool names this episode may call.

    Returns
    -------
    Callable
        An async ``can_use_tool`` callback for the SDK.
    """

    async def _only_benchmark_tools(
        tool_name: str,
        input_data: dict[str, Any],
        context: Any,
    ) -> PermissionResultAllow | PermissionResultDeny:
        if tool_name in allowed:
            return PermissionResultAllow(updated_input=input_data)
        return PermissionResultDeny(message=f"{tool_name} is not available in this episode.")

    return _only_benchmark_tools


@dataclass
class Episode:
    """One completed agent run.

    Attributes
    ----------
    budget : int
        Trials the agent was given.
    seed : int
        Environment seed.
    model : str
        Model identifier used.
    use_structure : bool
        Whether the free structure tool was available this episode.
    answer : dict or None
        The submitted ranking and rationale, if the agent submitted one.
    call_log : list of dict
        Every tool call made, in order, with arguments and returns.
    budget_spent : int
        Trials actually spent.
    n_tool_calls : int
        Number of tool calls recorded by the environment.
    turns : int
        Assistant turns taken.
    wall_seconds : float
        Wall-clock duration of the episode.
    usage : dict
        Token usage and cost as reported by the SDK.
    text : list of str
        The agent's own narration, turn by turn.
    stop_reason : str
        Why the episode ended: ``submitted``, ``max_turns`` or ``error``.
    """

    budget: int
    seed: int
    model: str
    use_structure: bool = False
    answer: dict[str, Any] | None = None
    call_log: list[dict[str, Any]] = field(default_factory=list)
    budget_spent: int = 0
    n_tool_calls: int = 0
    turns: int = 0
    wall_seconds: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    text: list[str] = field(default_factory=list)
    stop_reason: str = "error"


async def run_episode(
    budget: int = 40,
    seed: int = 0,
    model: str = DEFAULT_MODEL,
    max_turns: int = 40,
    env: Environment | None = None,
    use_structure: bool = False,
) -> Episode:
    """Run one agent episode end to end.

    Parameters
    ----------
    budget : int, optional
        Calculation trials the agent may spend.
    seed : int, optional
        Environment seed, controlling the resampling noise.
    model : str, optional
        Model identifier.
    max_turns : int, optional
        Hard bound on assistant turns, so a stuck agent cannot run forever.
    env : Environment, optional
        Pre-built environment. One is created if omitted.
    use_structure : bool, optional
        Give the agent the free structure tool. The only difference between
        the two experimental conditions.

    Returns
    -------
    Episode
        The trajectory and outcome.
    """
    env = env or make_environment(budget=budget, seed=seed)
    options = ClaudeAgentOptions(
        model=model,
        system_prompt=system_prompt(use_structure),
        mcp_servers={SERVER_NAME: build_server(env, include_structure=use_structure)},
        allowed_tools=tool_names(use_structure),
        can_use_tool=_gate_for(tool_names(use_structure)),
        setting_sources=[],
        max_turns=max_turns,
    )
    prompt = USER_PROMPT.format(budget=budget, n_candidates=len(env.candidates))

    episode = Episode(budget=budget, seed=seed, model=model, use_structure=use_structure)
    started = time.monotonic()

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            episode.turns += 1
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    episode.text.append(block.text.strip())
                elif isinstance(block, ToolUseBlock):
                    pass  # the environment's own call_log is the record of record
        elif isinstance(message, ResultMessage):
            episode.usage = {
                "total_cost_usd": getattr(message, "total_cost_usd", None),
                "usage": getattr(message, "usage", None),
                "num_turns": getattr(message, "num_turns", None),
            }

    episode.wall_seconds = round(time.monotonic() - started, 3)
    episode.answer = env.answer
    episode.call_log = env.call_log
    episode.budget_spent = env.spent
    episode.n_tool_calls = len(env.call_log)
    episode.stop_reason = (
        "submitted" if env.finished else ("max_turns" if episode.turns >= max_turns else "error")
    )
    return episode


def save_episode(episode: Episode, directory: Path = RESULTS_DIR) -> Path:
    """Write an episode to ``results/raw`` as JSON.

    Parameters
    ----------
    episode : Episode
        The episode to persist.
    directory : Path, optional
        Destination directory.

    Returns
    -------
    Path
        The file written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    condition = "struct" if episode.use_structure else "nostruct"
    name = f"agent_{condition}_b{episode.budget}_s{episode.seed}_{int(time.time())}.json"
    path = directory / name
    path.write_text(json.dumps(asdict(episode), indent=2, default=str))
    return path


def main() -> None:
    """Run a single episode from the command line."""
    import argparse

    parser = argparse.ArgumentParser(description="Run one fe-agent-bench episode.")
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument(
        "--structure", action="store_true", help="enable the free structure tool"
    )
    args = parser.parse_args()

    episode = asyncio.run(
        run_episode(
            budget=args.budget,
            seed=args.seed,
            model=args.model,
            max_turns=args.max_turns,
            use_structure=args.structure,
        )
    )
    path = save_episode(episode)

    print(f"stop_reason      : {episode.stop_reason}")
    print(f"turns            : {episode.turns}")
    print(f"tool calls       : {episode.n_tool_calls}")
    print(f"budget spent     : {episode.budget_spent}/{episode.budget}")
    if episode.answer:
        print(f"top 5            : {episode.answer['ranked_mutation_ids'][:5]}")
    print(f"trajectory       : {path}")


if __name__ == "__main__":
    main()
