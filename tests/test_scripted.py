"""Tests for the scripted, model-free policy."""

from __future__ import annotations

from fe_agent_bench.environment import REAL_DATASET, make_environment
from fe_agent_bench.scripted import run_scripted_episode


def _structure_calls(episode) -> int:
    return sum(1 for c in episode.call_log if c["tool"] == "get_structural_features")


def test_both_conditions_submit_within_budget() -> None:
    """Each condition finishes, submits a ranking, and never overspends."""
    for use_structure in (False, True):
        env = make_environment(40, seed=3)
        episode = run_scripted_episode(env, use_structure)
        assert episode.stop_reason == "submitted"
        assert episode.answer and len(episode.answer["ranked_mutation_ids"]) >= 5
        assert episode.budget_spent <= episode.budget


def test_only_the_structure_condition_calls_the_structure_tool() -> None:
    """The conditions differ in exactly the tool, and the tool is free."""
    off = run_scripted_episode(make_environment(40, seed=1), use_structure=False)
    on = run_scripted_episode(make_environment(40, seed=1), use_structure=True)
    assert _structure_calls(off) == 0
    assert _structure_calls(on) == 58
    assert on.use_structure and not off.use_structure


def test_same_seed_gives_the_same_episode() -> None:
    """The policy is deterministic given the seed."""
    a = run_scripted_episode(make_environment(40, seed=7), use_structure=True)
    b = run_scripted_episode(make_environment(40, seed=7), use_structure=True)
    assert a.answer == b.answer and a.budget_spent == b.budget_spent


def test_runs_on_the_real_vrc01_subset() -> None:
    """On the real subset it screens the 22 structured mutations and still submits."""
    env = make_environment(40, path=REAL_DATASET, seed=0, antibody="VRC01")
    episode = run_scripted_episode(env, use_structure=True)
    assert episode.stop_reason == "submitted"
    assert _structure_calls(episode) == 22
    assert not any(c.get("rejected") for c in episode.call_log)
