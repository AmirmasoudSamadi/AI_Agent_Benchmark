"""A scripted, model-free policy: screen cheaply, refine the best, submit.

Used to exercise the environment and metrics at zero cost, and to compare the
with-structure and without-structure conditions without a model. It is not one of
the benchmark baselines.

The policy is identical in both conditions. The only difference is the *order* in
which mutations are screened:

* without structure: a random order, reshuffled per seed;
* with structure: most buried first, using ``get_structural_features``.

When the budget cannot cover every mutation, that order decides which mutations
are ever looked at. When it can, order stops mattering.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np

from .agent import Episode
from .environment import Environment
from .tools import build_tools

SCREEN_FRACTION = 0.6
MAX_REFINED = 8
SUBMIT_DEPTH = 10
MODEL_NAME = "scripted:screen_refine"


def _call(sdk_tool: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Invoke an SDK tool and return its decoded payload."""
    raw = asyncio.run(sdk_tool.handler(args))
    return json.loads(raw["content"][0]["text"])


def run_scripted_episode(env: Environment, use_structure: bool) -> Episode:
    """Screen at one trial each, refine the leaders at five, then submit.

    Parameters
    ----------
    env : Environment
        A fresh episode.
    use_structure : bool
        Order the screen by burial if true, randomly if false. Mutations the
        structure tool refuses are screened after those it served.

    Returns
    -------
    Episode
        The finished episode, ready for scoring.
    """
    tools = build_tools(env, include_structure=use_structure)
    listing, calculate, submit = tools[:3]
    candidates = [c["mutation_id"] for c in _call(listing, {})["candidates"]]

    if use_structure:
        served: list[dict[str, Any]] = []
        refused: list[str] = []
        for mutation_id in candidates:
            payload = _call(tools[3], {"mutation_id": mutation_id})
            if "error" in payload:
                refused.append(mutation_id)
            else:
                served.append(payload)
        served.sort(key=lambda f: (f["burial"], f["n_contacts"]), reverse=True)
        order = [f["mutation_id"] for f in served] + refused
    else:
        rng = np.random.default_rng(10_000 + env.seed)
        order = [str(m) for m in rng.permutation(candidates)]

    screened: list[tuple[float, str]] = []
    screen_budget = int(SCREEN_FRACTION * env.budget)
    for mutation_id in order:
        if env.spent >= screen_budget or env.remaining_budget < 1:
            break
        result = _call(calculate, {"mutation_id": mutation_id, "n_trials": 1})
        screened.append((result["ddg"], mutation_id))
    screened.sort(reverse=True)

    refined: list[tuple[float, str]] = []
    for _, mutation_id in screened[:MAX_REFINED]:
        if env.remaining_budget < 5:
            break
        result = _call(calculate, {"mutation_id": mutation_id, "n_trials": 5})
        refined.append((result["ddg"], mutation_id))
    refined.sort(reverse=True)

    refined_ids = {m for _, m in refined}
    ranked = [m for _, m in refined] + [m for _, m in screened if m not in refined_ids]
    _call(submit, {"ranked_mutation_ids": ranked[:SUBMIT_DEPTH], "rationale": "scripted"})

    return Episode(
        budget=env.budget,
        seed=env.seed,
        model=MODEL_NAME,
        use_structure=use_structure,
        answer=env.answer,
        call_log=env.call_log,
        budget_spent=env.spent,
        n_tool_calls=len(env.call_log),
        stop_reason="submitted" if env.finished else "error",
    )
