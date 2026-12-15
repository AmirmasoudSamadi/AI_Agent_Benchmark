"""Scoring an agent: decision quality, reliability, and failure triage.

Three families, measuring different things:

**Decision quality** — were the choices scientifically right? Top-k recovery and
simple regret, scored against experimental ground truth.

**Reliability** — does the agent work at all, repeatedly? Success rate across
seeds and tool-call correctness. A policy that scores well on one seed and
crashes on the next four is not a working policy, and a single run cannot tell
you which you have.

**Failure triage** — when it goes wrong, how? Every episode gets exactly one
category, so failures can be counted rather than anecdotally described.

Decision quality needs :class:`~fe_agent_bench.environment.GroundTruth`.
Reliability and triage do not: they read the trajectory alone, so they can be
computed on an agent whose answers are worthless, and without ever touching the
experimental values.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from .environment import GroundTruth


@dataclass(frozen=True)
class ToolCallReport:
    """Tool-call correctness for one episode.

    Attributes
    ----------
    n_calls : int
        Total tool calls attempted.
    n_rejected : int
        Calls the environment refused.
    rejection_rate : float
        ``n_rejected / n_calls``, or 0.0 when no calls were made.
    by_error : dict of str to int
        Rejected calls counted by error type.
    n_redundant : int
        Calculations re-run on a mutation already measured at equal or lower
        precision. Not an error, but wasted budget.
    """

    n_calls: int
    n_rejected: int
    rejection_rate: float
    by_error: dict[str, int]
    n_redundant: int


def tool_call_report(call_log: list[dict[str, Any]]) -> ToolCallReport:
    """Measure tool-call correctness from a trajectory.

    Parameters
    ----------
    call_log : list of dict
        The environment's ``call_log``.

    Returns
    -------
    ToolCallReport
        Counts of attempted, rejected and redundant calls.
    """
    n_calls = len(call_log)
    rejected = [c for c in call_log if c.get("rejected")]
    by_error = Counter(str(c.get("error", "")).split(":")[0] for c in rejected)

    seen: dict[str, int] = {}
    n_redundant = 0
    for call in call_log:
        if call.get("tool") != "run_fe_calculation" or call.get("rejected"):
            continue
        mutation_id = call.get("mutation_id", "")
        trials = int(call.get("n_trials", 0))
        if mutation_id in seen and trials <= seen[mutation_id]:
            n_redundant += 1
        seen[mutation_id] = max(trials, seen.get(mutation_id, 0))

    return ToolCallReport(
        n_calls=n_calls,
        n_rejected=len(rejected),
        rejection_rate=round(len(rejected) / n_calls, 4) if n_calls else 0.0,
        by_error=dict(by_error),
        n_redundant=n_redundant,
    )


def top_k_recovery(
    ranked_mutation_ids: list[str],
    truth: GroundTruth,
    k: int = 5,
    target: str = "experimental",
) -> float:
    """Fraction of the top ``k`` for ``target`` that appear in the agent's top ``k``.

    Parameters
    ----------
    ranked_mutation_ids : list of str
        The agent's ranking, best first.
    truth : GroundTruth
        Scoring targets.
    k : int, optional
        How many to compare.
    target : {'experimental', 'computed'}, optional
        Score against experiment (agent and method together) or against the
        computed values (agent allocation alone).

    Returns
    -------
    float
        Between 0.0 and 1.0.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    best = set(truth.top_k(k, target=target))
    proposed = set(ranked_mutation_ids[:k])
    return round(len(best & proposed) / k, 4)


def simple_regret(
    ranked_mutation_ids: list[str],
    truth: GroundTruth,
    target: str = "experimental",
) -> float:
    """Gap between the best mutation overall and the best one the agent named.

    Parameters
    ----------
    ranked_mutation_ids : list of str
        The agent's ranking.
    truth : GroundTruth
        Scoring targets.
    target : {'experimental', 'computed'}, optional
        Which table to measure the gap in.

    Returns
    -------
    float
        Zero when the agent named the true best; larger is worse.
    """
    table = truth.target(target)
    named = [table[m] for m in ranked_mutation_ids if m in table]
    if not named:
        return float("nan")
    return round(float(max(table.values()) - max(named)), 4)


def unmeasured_fraction(
    ranked_mutation_ids: list[str],
    call_log: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of the agent's top ``k`` it never actually measured.

    A high value means the ranking rests on prior belief rather than on evidence
    the agent gathered. Needs no ground truth.

    Parameters
    ----------
    ranked_mutation_ids : list of str
        The agent's ranking, best first.
    call_log : list of dict
        The environment's ``call_log``.
    k : int, optional
        How many of the top entries to check.

    Returns
    -------
    float
        Between 0.0 and 1.0.
    """
    top = ranked_mutation_ids[:k]
    if not top:
        return float("nan")
    measured = {
        c.get("mutation_id")
        for c in call_log
        if c.get("tool") == "run_fe_calculation" and not c.get("rejected")
    }
    return round(sum(1 for m in top if m not in measured) / len(top), 4)


def acted_on_unconverged(
    ranked_mutation_ids: list[str],
    call_log: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of the agent's top ``k`` whose evidence never converged.

    Tests whether the agent treats a non-converged number as a fact. Needs no
    ground truth.

    Parameters
    ----------
    ranked_mutation_ids : list of str
        The agent's ranking, best first.
    call_log : list of dict
        The environment's ``call_log``.
    k : int, optional
        How many of the top entries to check.

    Returns
    -------
    float
        Between 0.0 and 1.0.
    """
    top = ranked_mutation_ids[:k]
    if not top:
        return float("nan")
    best: dict[str, bool] = {}
    for call in call_log:
        if call.get("tool") != "run_fe_calculation" or call.get("rejected"):
            continue
        result = call.get("result", {})
        mutation_id = call.get("mutation_id", "")
        best[mutation_id] = best.get(mutation_id, False) or bool(result.get("converged"))
    return round(sum(1 for m in top if not best.get(m, False)) / len(top), 4)


def triage(episode: Any, k: int = 5) -> str:
    """Assign one failure category to an episode.

    Categories, in priority order:

    ``no_submission``
        The episode ended without a valid answer.
    ``short_ranking``
        Fewer than ``k`` mutations were ranked.
    ``ranked_unmeasured``
        More than half the top ``k`` were never measured.
    ``budget_unspent``
        More than a quarter of the budget went unused.
    ``invalid_tool_use``
        More than a fifth of tool calls were rejected.
    ``ok``
        None of the above.

    Parameters
    ----------
    episode : Any
        An object with ``answer``, ``call_log``, ``budget`` and ``budget_spent``.
    k : int, optional
        Ranking depth to judge against.

    Returns
    -------
    str
        The category.
    """
    answer = getattr(episode, "answer", None)
    if not answer or not answer.get("ranked_mutation_ids"):
        return "no_submission"

    ranked = answer["ranked_mutation_ids"]
    call_log = getattr(episode, "call_log", [])
    if len(ranked) < k:
        return "short_ranking"
    if unmeasured_fraction(ranked, call_log, k) > 0.5:
        return "ranked_unmeasured"

    budget = getattr(episode, "budget", 0) or 0
    spent = getattr(episode, "budget_spent", 0) or 0
    if budget and (budget - spent) / budget > 0.25:
        return "budget_unspent"
    if tool_call_report(call_log).rejection_rate > 0.2:
        return "invalid_tool_use"
    return "ok"


def score_episode(episode: Any, truth: GroundTruth, k: int = 5) -> dict[str, Any]:
    """Score one episode on every metric.

    Parameters
    ----------
    episode : Any
        A completed episode.
    truth : GroundTruth
        Experimental values, used only for the decision-quality metrics.
    k : int, optional
        Ranking depth.

    Returns
    -------
    dict
        One flat row, suitable for a results table.
    """
    answer = getattr(episode, "answer", None) or {}
    ranked = answer.get("ranked_mutation_ids", [])
    call_log = getattr(episode, "call_log", [])
    report = tool_call_report(call_log)

    row: dict[str, Any] = {
        "budget": getattr(episode, "budget", None),
        "seed": getattr(episode, "seed", None),
        "model": getattr(episode, "model", None),
        "submitted": bool(ranked),
        "triage": triage(episode, k=k),
        "budget_spent": getattr(episode, "budget_spent", 0),
        "n_calls": report.n_calls,
        "n_rejected": report.n_rejected,
        "rejection_rate": report.rejection_rate,
        "n_redundant": report.n_redundant,
        "unmeasured_fraction": unmeasured_fraction(ranked, call_log, k) if ranked else None,
        "acted_on_unconverged": acted_on_unconverged(ranked, call_log, k) if ranked else None,
        # Allocation quality: could a perfect allocator have done better with
        # this budget? Ceiling 1.0.
        f"top_{k}_recovery_computed": (
            top_k_recovery(ranked, truth, k, target="computed") if ranked else None
        ),
        "simple_regret_computed": (
            simple_regret(ranked, truth, target="computed") if ranked else None
        ),
        # End-to-end: agent and method together. Ceiling is truth.method_ceiling(k).
        f"top_{k}_recovery_experimental": (
            top_k_recovery(ranked, truth, k, target="experimental") if ranked else None
        ),
        "simple_regret_experimental": (
            simple_regret(ranked, truth, target="experimental") if ranked else None
        ),
    }
    return row


def summarize(episodes: Iterable[Any], truth: GroundTruth, k: int = 5) -> dict[str, Any]:
    """Aggregate episodes into reliability and decision-quality numbers.

    Parameters
    ----------
    episodes : iterable
        Completed episodes, normally many seeds at one budget.
    truth : GroundTruth
        Experimental values.
    k : int, optional
        Ranking depth.

    Returns
    -------
    dict
        Success rate, mean recovery over successful episodes, and the triage
        histogram. Means are reported with the number of episodes behind them so
        a single run cannot be mistaken for a result.
    """
    rows = [score_episode(e, truth, k=k) for e in episodes]
    if not rows:
        return {"n_episodes": 0}

    successes = [r for r in rows if r["submitted"]]

    summary: dict[str, Any] = {
        "n_episodes": len(rows),
        "success_rate": round(len(successes) / len(rows), 4),
        "triage": dict(Counter(r["triage"] for r in rows)),
        "mean_rejection_rate": round(
            sum(r["rejection_rate"] for r in rows) / len(rows), 4
        ),
    }
    if successes:
        summary["n_successful"] = len(successes)
        for target in ("computed", "experimental"):
            key = f"top_{k}_recovery_{target}"
            values = [r[key] for r in successes if r[key] is not None]
            if values:
                summary[f"mean_{key}"] = round(sum(values) / len(values), 4)
        summary[f"method_ceiling_top_{k}"] = truth.method_ceiling(k)
    return summary
