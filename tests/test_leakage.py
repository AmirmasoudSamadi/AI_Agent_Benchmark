"""The leakage guard: experimental values must be unreachable from any tool return.

This is the most important test in the repository. Never weaken it.

It checks three things:

1. No tool return value, over every mutation and every ``n_trials``, contains an
   experimental value or the private columns that carry them.
2. The experimental values are not reachable from the environment object graph,
   so no future tool can read one even by accident.
3. The budget cannot go negative.
"""

from __future__ import annotations

import asyncio
import gc
import json
from typing import Any

import pandas as pd
import pytest

from fe_agent_bench.environment import (
    DEFAULT_DATASET,
    PRIVATE_COLUMNS,
    REFERENCE_TRIALS,
    BudgetExhausted,
    Environment,
    load_dataset,
    make_environment,
)
from fe_agent_bench.tools import build_tools


def _call(sdk_tool: Any, args: dict[str, Any]) -> str:
    """Invoke an SDK tool and return its serialized return value."""
    return json.dumps(asyncio.run(sdk_tool.handler(args)))


def _sweep(env: Environment) -> list[tuple[str, int, str]]:
    """Exercise every tool over every candidate at every trial count.

    Returns
    -------
    list of (str, int, str)
        ``(mutation_id, n_trials, serialized_return)`` for each calculation,
        plus one entry each for the listing and submission tools.
    """
    listing, calculate, submit = build_tools(env)
    out = [("", 0, _call(listing, {}))]
    for candidate in env.candidates:
        for n_trials in range(1, REFERENCE_TRIALS + 1):
            env.budget += n_trials  # keep the sweep from ending on budget
            out.append(
                (
                    candidate.mutation_id,
                    n_trials,
                    _call(
                        calculate,
                        {"mutation_id": candidate.mutation_id, "n_trials": n_trials},
                    ),
                )
            )
    out.append(
        (
            "",
            0,
            _call(
                submit,
                {
                    "ranked_mutation_ids": [c.mutation_id for c in env.candidates[:5]],
                    "rationale": "sweep",
                },
            ),
        )
    )
    return out


def test_private_column_names_never_appear_in_tool_output() -> None:
    """No tool return mentions a private column, on any code path."""
    env = make_environment(budget=10_000)
    output = "\n".join(text for _, _, text in _sweep(env))
    for column in PRIVATE_COLUMNS:
        assert column not in output, f"private column {column!r} appeared in tool output"


def test_full_precision_calls_return_the_computed_value() -> None:
    """At full precision every returned ddG is the stored computed value.

    This is the path on which a leak would be visible directly: a substituted
    experimental value would show up as a mismatch here.
    """
    frame = pd.read_csv(DEFAULT_DATASET).set_index("mutation_id")
    env = make_environment(budget=10_000)

    for candidate in env.candidates:
        env.budget += REFERENCE_TRIALS
        result = env.run_calculation(candidate.mutation_id, n_trials=REFERENCE_TRIALS)
        row = frame.loc[candidate.mutation_id]
        assert result.ddg == pytest.approx(float(row["ddg_computed"]), abs=1e-3)
        assert result.ddg != pytest.approx(float(row["ddg_experimental"]), abs=1e-9) or (
            float(row["ddg_computed"]) == pytest.approx(float(row["ddg_experimental"]))
        )


def test_reduced_precision_calls_perturb_the_computed_value_only() -> None:
    """Noisy estimates stay near the computed value, never near the experimental one.

    A cheap call adds noise scaled from the stored uncertainty. Every returned
    value must therefore sit within a wide band around the *computed* value; a
    value drawn from or shifted toward the experimental number would escape it.
    """
    frame = pd.read_csv(DEFAULT_DATASET).set_index("mutation_id")
    env = make_environment(budget=10_000)

    for mutation_id, n_trials, text in _sweep(env):
        if not mutation_id:
            continue
        payload = json.loads(json.loads(text)["content"][0]["text"])
        if "error" in payload:
            continue
        row = frame.loc[mutation_id]
        computed = float(row["ddg_computed"])
        sem = float(row["ddg_computed_sem"])
        scale = (REFERENCE_TRIALS / n_trials) ** 0.5
        tolerance = 6.0 * sem * max(scale, 1.0) + 1e-3
        assert abs(payload["ddg"] - computed) <= tolerance, (
            f"{mutation_id} at n_trials={n_trials} returned {payload['ddg']}, "
            f"too far from the computed value {computed}"
        )


def test_experimental_values_not_reachable_from_environment() -> None:
    """The experimental values are absent from the environment object graph."""
    _, truth = load_dataset()
    env = make_environment(budget=100)

    seen: set[int] = set()
    frontier = [env]
    while frontier:
        obj = frontier.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        assert obj is not truth, "GroundTruth is reachable from the Environment"
        assert not isinstance(obj, type(truth)), "a GroundTruth is held by the Environment"
        frontier.extend(
            o for o in gc.get_referents(obj) if not isinstance(o, (str, bytes, int, float))
        )


def test_budget_cannot_go_negative() -> None:
    """Spending is refused once the remaining budget cannot cover a call."""
    env = make_environment(budget=4)
    first = env.candidates[0].mutation_id
    second = env.candidates[1].mutation_id

    env.run_calculation(first, n_trials=3)
    assert env.remaining_budget == 1

    with pytest.raises(BudgetExhausted):
        env.run_calculation(second, n_trials=2)

    assert env.remaining_budget == 1
    assert env.spent <= env.budget


def test_budget_exhaustion_is_reported_through_the_tool() -> None:
    """An over-budget tool call returns an error instead of spending."""
    env = make_environment(budget=2)
    _, calculate, _ = build_tools(env)
    returned = _call(calculate, {"mutation_id": env.candidates[0].mutation_id, "n_trials": 5})

    assert "BudgetExhausted" in returned
    assert env.spent == 0
    assert env.remaining_budget == 2


def test_structure_tool_is_off_by_default() -> None:
    """The two experimental conditions differ in exactly one tool."""
    env = make_environment(budget=10)
    assert len(build_tools(env)) == 3
    assert len(build_tools(env, include_structure=True)) == 4


def test_structure_tool_returns_only_public_fields() -> None:
    """The structure tool returns structure and nothing that came from the answer key.

    Every candidate is queried. The payload keys must be exactly the identifier
    and the declared structural columns, and no private column name may appear.
    """
    from fe_agent_bench.environment import STRUCTURE_COLUMNS

    env = make_environment(budget=10)
    structure_tool = build_tools(env, include_structure=True)[-1]

    for candidate in env.candidates:
        text = _call(structure_tool, {"mutation_id": candidate.mutation_id})
        payload = json.loads(json.loads(text)["content"][0]["text"])
        assert set(payload) == {"mutation_id", *STRUCTURE_COLUMNS}, payload
        for column in PRIVATE_COLUMNS:
            assert column not in text

    assert env.spent == 0, "the structure tool must be free"


def test_structure_tool_refuses_unknown_mutation_and_logs_it() -> None:
    """A bad structure call is returned as an error, logged, and costs nothing."""
    env = make_environment(budget=10)
    structure_tool = build_tools(env, include_structure=True)[-1]
    text = _call(structure_tool, {"mutation_id": "NOT_REAL"})

    assert "KeyError" in text
    assert env.spent == 0
    assert any(c.get("rejected") and c["tool"] == "get_structural_features" for c in env.call_log)


# --- the structure tool on the real dataset --------------------------------

from fe_agent_bench.environment import REAL_DATASET, REAL_STRUCTURE_FEATURES  # noqa: E402


def _real_env():
    return make_environment(budget=10, path=REAL_DATASET)


def test_real_structure_tool_serves_vrc01_and_refuses_the_rest() -> None:
    """22 VRC01 rows get features; the other 36 get a refusal, logged, never a value."""
    from fe_agent_bench.environment import STRUCTURE_COLUMNS

    env = _real_env()
    tool = build_tools(env, include_structure=True)[-1]
    served = refused = 0
    for candidate in env.candidates:
        text = _call(tool, {"mutation_id": candidate.mutation_id})
        payload = json.loads(json.loads(text)["content"][0]["text"])
        if candidate.antibody == "VRC01":
            assert set(payload) == {"mutation_id", *STRUCTURE_COLUMNS}, payload
            served += 1
        else:
            assert payload == {"error": "LookupError: 'no structure for this antibody'"} or (
                "no structure for this antibody" in payload["error"]
            ), payload
            assert not any(c in text for c in STRUCTURE_COLUMNS)
            refused += 1
        for column in PRIVATE_COLUMNS:
            assert column not in text
    assert (served, refused) == (22, 36)
    rejected = [c for c in env.call_log if c.get("rejected")]
    assert len(rejected) == 36
    assert env.spent == 0


def test_real_structure_tool_refuses_everything_without_the_features_file(tmp_path) -> None:
    """With no features file the tool refuses every mutation rather than inventing data."""
    env = make_environment(
        budget=10, path=REAL_DATASET, structure_path=tmp_path / "does_not_exist.csv"
    )
    # An explicit missing path falls through to the default only when the path is None.
    assert env.structure == {}
    tool = build_tools(env, include_structure=True)[-1]
    text = _call(tool, {"mutation_id": env.candidates[0].mutation_id})
    assert "no structural features available" in text
    assert env.spent == 0


def test_features_file_with_an_energy_column_is_rejected(tmp_path) -> None:
    """A features file may hold only features; anything else is refused at load."""
    bad = tmp_path / "bad.csv"
    pd.DataFrame(
        {"mutation_id": ["VRC01_I30A"], "burial": [0.5], "n_contacts": [1], "ddg_computed": [0.6]}
    ).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        make_environment(budget=10, path=REAL_DATASET, structure_path=bad)


def test_antibody_filter_restricts_candidates_and_truth() -> None:
    """The subset's candidates and its ground truth cover the same 22 rows."""
    env = make_environment(budget=10, path=REAL_DATASET, antibody="VRC01")
    _public, truth = load_dataset(REAL_DATASET, antibody="VRC01")
    assert len(env.candidates) == 22
    assert set(truth.values) == {c.mutation_id for c in env.candidates}


def test_synthetic_default_is_unchanged_by_the_real_data_support() -> None:
    """The synthetic fixture still carries its own 58 structural rows and is the default."""
    env = make_environment(budget=10)
    assert len(env.candidates) == 58 and len(env.structure) == 58
    assert REAL_STRUCTURE_FEATURES.name == "vrc01_structure_features.csv"


# --- the batch "all" option of the structure tool --------------------------


def test_all_option_returns_only_identifiers_and_features_synthetic() -> None:
    """'all' returns every candidate's features in one call, and nothing private."""
    from fe_agent_bench.environment import STRUCTURE_COLUMNS

    env = make_environment(budget=10)
    tool = build_tools(env, include_structure=True)[-1]
    text = _call(tool, {"mutation_id": "all"})
    payload = json.loads(json.loads(text)["content"][0]["text"])
    assert set(payload) == {"features", "no_structure"}
    assert len(payload["features"]) == 58 and payload["no_structure"] == []
    for row in payload["features"]:
        assert set(row) == {"mutation_id", *STRUCTURE_COLUMNS}
    for column in PRIVATE_COLUMNS:
        assert column not in text
    assert env.spent == 0


def test_all_option_on_the_real_dataset_lists_missing_structures() -> None:
    """On the full real file, 'all' serves 22 and names the 36 that have none."""
    env = _real_env()
    tool = build_tools(env, include_structure=True)[-1]
    payload = json.loads(json.loads(_call(tool, {"mutation_id": "all"}))["content"][0]["text"])
    assert len(payload["features"]) == 22 and len(payload["no_structure"]) == 36
    assert env.spent == 0


def test_all_option_refuses_when_there_are_no_features(tmp_path) -> None:
    """With no features file, 'all' is a logged refusal, never an empty success."""
    env = make_environment(
        budget=10, path=REAL_DATASET, structure_path=tmp_path / "missing.csv"
    )
    tool = build_tools(env, include_structure=True)[-1]
    text = _call(tool, {"mutation_id": "all"})
    assert "no structural features available" in text
    assert env.call_log[-1].get("rejected") is True
