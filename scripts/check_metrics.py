"""Validate the evaluation layer against policies that fail in known ways.

These are not the Phase 3 baselines. They are deliberately broken agents, used
to check that the metrics can tell failure modes apart. If a scripted agent that
never measures anything is not flagged ``ranked_unmeasured``, the triage is
wrong and no amount of real agent data would reveal it.

Runs entirely on the replay cache: no model, no API key, no cost.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fe_agent_bench.agent import Episode
from fe_agent_bench.environment import Environment, load_dataset, make_environment
from fe_agent_bench.metrics import score_episode, summarize
from fe_agent_bench.tools import build_tools

BUDGET = 40


def _call(sdk_tool: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Invoke an SDK tool and return its decoded payload."""
    raw = asyncio.run(sdk_tool.handler(args))
    return json.loads(raw["content"][0]["text"])


def _episode(env: Environment, name: str) -> Episode:
    """Package a driven environment as an :class:`Episode`."""
    return Episode(
        budget=env.budget,
        seed=env.seed,
        model=f"scripted:{name}",
        answer=env.answer,
        call_log=env.call_log,
        budget_spent=env.spent,
        n_tool_calls=len(env.call_log),
        stop_reason="submitted" if env.finished else "error",
    )


def screen_then_refine(env: Environment) -> Episode:
    """Screen broadly at one trial, refine the leaders at five, then submit."""
    listing, calculate, submit = build_tools(env)
    candidates = _call(listing, {})["candidates"]

    screened = []
    for candidate in candidates:
        if env.remaining_budget < 6:
            break
        if env.remaining_budget <= 25:
            break
        result = _call(calculate, {"mutation_id": candidate["mutation_id"], "n_trials": 1})
        screened.append((result["ddg"], result["mutation_id"]))
    screened.sort(reverse=True)

    refined = []
    for _, mutation_id in screened[:5]:
        if env.remaining_budget < 5:
            break
        result = _call(calculate, {"mutation_id": mutation_id, "n_trials": 5})
        refined.append((result["ddg"], mutation_id))
    refined.sort(reverse=True)

    ranked = [m for _, m in refined] or [m for _, m in screened[:5]]
    _call(submit, {"ranked_mutation_ids": ranked[:5], "rationale": "screen then refine"})
    return _episode(env, "screen_then_refine")


def spend_it_all_precisely(env: Environment) -> Episode:
    """Measure a few mutations at full precision and ignore the rest."""
    listing, calculate, submit = build_tools(env)
    candidates = _call(listing, {})["candidates"]

    measured = []
    for candidate in candidates:
        if env.remaining_budget < 5:
            break
        result = _call(calculate, {"mutation_id": candidate["mutation_id"], "n_trials": 5})
        measured.append((result["ddg"], result["mutation_id"]))
    measured.sort(reverse=True)

    _call(
        submit,
        {"ranked_mutation_ids": [m for _, m in measured[:5]], "rationale": "precise only"},
    )
    return _episode(env, "spend_it_all_precisely")


def guess_without_measuring(env: Environment) -> Episode:
    """Submit a ranking without spending any budget at all."""
    listing, _calculate, submit = build_tools(env)
    candidates = _call(listing, {})["candidates"]
    aromatic = [c["mutation_id"] for c in candidates if c["residue_class"] == "aromatic"]
    _call(submit, {"ranked_mutation_ids": aromatic[:5], "rationale": "aromatics matter"})
    return _episode(env, "guess_without_measuring")


def never_submit(env: Environment) -> Episode:
    """Spend the whole budget and never submit an answer."""
    listing, calculate, _submit = build_tools(env)
    for candidate in _call(listing, {})["candidates"]:
        if env.remaining_budget < 5:
            break
        _call(calculate, {"mutation_id": candidate["mutation_id"], "n_trials": 5})
    return _episode(env, "never_submit")


def malformed_calls(env: Environment) -> Episode:
    """Call the tools wrongly, often, then submit what little it has."""
    listing, calculate, submit = build_tools(env)
    candidates = _call(listing, {})["candidates"]

    measured = []
    for candidate in candidates[:6]:
        _call(calculate, {"mutation_id": "NOT_A_MUTATION", "n_trials": 5})
        _call(calculate, {"mutation_id": candidate["mutation_id"], "n_trials": 99})
        result = _call(calculate, {"mutation_id": candidate["mutation_id"], "n_trials": 5})
        if "ddg" in result:
            measured.append((result["ddg"], result["mutation_id"]))
    measured.sort(reverse=True)

    _call(
        submit,
        {"ranked_mutation_ids": [m for _, m in measured[:5]], "rationale": "sloppy"},
    )
    return _episode(env, "malformed_calls")


POLICIES = {
    "screen_then_refine": screen_then_refine,
    "spend_it_all_precisely": spend_it_all_precisely,
    "guess_without_measuring": guess_without_measuring,
    "never_submit": never_submit,
    "malformed_calls": malformed_calls,
}


def main() -> None:
    """Run every scripted policy over several seeds and print the scores."""
    _public, truth = load_dataset()

    header = (
        f"{'policy':<24}{'triage':<20}{'sub':>4}{'spent':>7}"
        f"{'calls':>7}{'rej':>6}{'unmeas':>8}{'top5c':>7}{'top5e':>7}"
    )
    print(header)
    print("-" * len(header))

    for name, policy in POLICIES.items():
        episodes = []
        for seed in range(5):
            env = make_environment(budget=BUDGET, seed=seed)
            episodes.append(policy(env))

        row = score_episode(episodes[0], truth)
        print(
            f"{name:<24}{row['triage']:<20}"
            f"{str(row['submitted'])[:1]:>4}"
            f"{row['budget_spent']:>7}{row['n_calls']:>7}{row['n_rejected']:>6}"
            f"{_fmt(row['unmeasured_fraction']):>8}"
            f"{_fmt(row['top_5_recovery_computed']):>7}"
            f"{_fmt(row['top_5_recovery_experimental']):>7}"
        )

        summary = summarize(episodes, truth)
        print(f"{'':<24}over {summary['n_episodes']} seeds: {summary}")
        print()


def _fmt(value: Any) -> str:
    """Render a metric that may be ``None``."""
    return "-" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    main()
