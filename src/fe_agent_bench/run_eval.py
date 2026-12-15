"""Batch runner: many seeded episodes, with a cost cap, resume and a summary.

One run is one *condition*: a dataset, a structure setting, a budget and a model.
Each seed is one episode and is appended to ``<out>/episodes.jsonl`` as it
finishes, so an interrupted run never repays for finished seeds.

Real-model episodes spend money and need ``ANTHROPIC_API_KEY``. ``--dry-run``
runs the scripted agents through exactly the same code path at zero cost and
needs no key.

Examples
--------
Zero-cost rehearsal of the whole pipeline::

    python -m fe_agent_bench.run_eval --dataset real --structure on \\
        --budget 40 --episodes 20 --out runs/rehearsal --dry-run

``--dataset real`` runs on the 22 VRC01 mutations, the only rows with a
structure, so both structure settings see identical candidates. Structure-derived
features come from a homology model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from .agent import DEFAULT_MODEL, PROMPT_VERSION, Episode, run_episode
from .environment import (
    REAL_DATASET,
    SYNTHETIC_DATASET,
    GroundTruth,
    load_dataset,
    make_environment,
)
from .metrics import score_episode, summarize
from .scripted import MODEL_NAME as SCRIPTED_MODEL
from .scripted import run_scripted_episode

#: Dollars per million tokens. ONE place to edit. ``cache_read`` and
#: ``cache_write`` for Haiku 5.5 are ASSUMED from the usual 0.1x and 1.25x of the
#: input price (the published table lists only input and output). Prices apply to
#: prompts up to 100K tokens; this benchmark's prompts are far shorter.
PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
}

DEFAULT_MAX_TURNS = 15
MAX_CONSECUTIVE_ERRORS = 3
DEFAULT_MAX_COST_USD = 2.0
MIN_REPORTABLE_EPISODES = 20
EPISODES_FILE = "episodes.jsonl"
CONFIG_FILE = "config.json"
RUNS_DIR = Path("runs")
EPISODE_FIELDS = {f.name for f in fields(Episode)}

#: Signature of a function that runs one seed and returns a finished episode.
EpisodeFn = Callable[[argparse.Namespace, int], Episode]


# --- cost ---------------------------------------------------------------


def cost_usd(usage: dict[str, Any] | None, model: str) -> float:
    """Convert one episode's token usage to dollars.

    Parameters
    ----------
    usage : dict or None
        The SDK's ``usage`` mapping (``input_tokens``, ``output_tokens``,
        ``cache_read_input_tokens``, ``cache_creation_input_tokens``). Missing
        keys count as zero.
    model : str
        Model identifier, looked up in :data:`PRICES_USD_PER_MTOK`.

    Returns
    -------
    float
        Dollars.

    Raises
    ------
    KeyError
        If the model has no entry in the price table. Add one rather than guess.
    """
    prices = PRICES_USD_PER_MTOK[model]
    usage = usage or {}
    tokens = {
        "input": usage.get("input_tokens") or 0,
        "output": usage.get("output_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "cache_write": usage.get("cache_creation_input_tokens") or 0,
    }
    return sum(tokens[k] * prices[k] for k in tokens) / 1_000_000


def may_start_next(costs: list[float], max_cost_usd: float) -> bool:
    """Decide whether another episode fits under the cost cap.

    The rule is: stop if the running total plus the mean cost so far would exceed
    the cap. With nothing spent yet there is no mean, so the first episode runs.

    Parameters
    ----------
    costs : list of float
        Dollar cost of every finished episode in this run folder.
    max_cost_usd : float
        The cap.

    Returns
    -------
    bool
        True if the next episode may start.
    """
    if not costs:
        return True
    total = sum(costs)
    return total + total / len(costs) <= max_cost_usd


# --- persistence --------------------------------------------------------


def _read_lines(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping a final line cut short by an interruption."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_finished(out: Path) -> dict[int, dict[str, Any]]:
    """Return finished episodes in ``out``, keyed by seed.

    Parameters
    ----------
    out : Path
        The run folder.

    Returns
    -------
    dict
        Seed -> the stored JSON record.
    """
    return {row["seed"]: row for row in _read_lines(out / EPISODES_FILE)}


def episode_record(episode: Episode, args: argparse.Namespace, cost: float) -> dict[str, Any]:
    """Build the JSON record written for one finished episode."""
    record = asdict(episode)
    record.update(
        condition="structure" if episode.use_structure else "no_structure",
        dataset=args.dataset,
        cost_usd=round(cost, 6),
        prompt_version=PROMPT_VERSION if not args.dry_run else "scripted",
    )
    return record


def record_to_episode(record: dict[str, Any]) -> Episode:
    """Rebuild an :class:`Episode` from a stored record."""
    return Episode(**{k: v for k, v in record.items() if k in EPISODE_FIELDS})


def _check_config(out: Path, args: argparse.Namespace) -> None:
    """Refuse to mix different conditions in one folder.

    Raises
    ------
    SystemExit
        If ``out`` already holds a run with a different dataset, structure
        setting, budget or model.
    """
    config = {
        "dataset": args.dataset,
        "structure": args.structure,
        "budget": args.budget,
        "model": args.model,
        "max_turns": args.max_turns,
        "prompt_version": PROMPT_VERSION if not args.dry_run else "scripted",
    }
    path = out / CONFIG_FILE
    if path.exists():
        old = json.loads(path.read_text())
        if old != config:
            sys.exit(
                f"{out} already holds a different run {old}; this one is {config}. "
                "Use a new --out folder."
            )
    else:
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2))


# --- statistics ---------------------------------------------------------


def mean_ci95(values: list[float]) -> tuple[float, float]:
    """Mean and half-width of a 95% normal confidence interval.

    Parameters
    ----------
    values : list of float
        One value per episode.

    Returns
    -------
    mean, half_width : float
        ``half_width`` is NaN with fewer than two values.
    """
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, 1.96 * sd / math.sqrt(n)


def wilson_ci95(successes: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for a proportion.

    Parameters
    ----------
    successes, n : int
        Count and trials.

    Returns
    -------
    low, high : float
    """
    z = 1.96
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def report(episodes: list[Episode], truth: GroundTruth, n_candidates: int, label: str) -> str:
    """Format the batch summary, with the number of episodes beside every figure.

    Parameters
    ----------
    episodes : list of Episode
        Finished episodes of one condition.
    truth : GroundTruth
        Ground truth for scoring; never shown to the agent.
    n_candidates : int
        Number of mutations in the candidate set.
    label : str
        Condition description to print as a heading.

    Returns
    -------
    str
        The text report.
    """
    n = len(episodes)
    if n == 0:
        return f"{label}\nno finished episodes"
    summary = summarize(episodes, truth)
    rows = [score_episode(e, truth) for e in episodes]
    ok = [r for r in rows if r["submitted"]]
    out = [label, f"n episodes = {n}   n candidates = {n_candidates}   (95% CIs)"]
    if n < MIN_REPORTABLE_EPISODES:
        out.append(
            f"WARNING: n = {n} is below {MIN_REPORTABLE_EPISODES}; "
            "CLAUDE.md does not allow reporting these as results."
        )
    low, high = wilson_ci95(len(ok), n)
    out.append(
        f"success rate (submitted a ranking): {summary['success_rate']:.2f} "
        f"[{low:.2f}, {high:.2f}]   n = {n}"
    )
    out.append(f"triage counts (n = {n}): {summary['triage']}")
    for target in ("computed", "experimental"):
        key = f"top_5_recovery_{target}"
        values = [r[key] for r in ok if r[key] is not None]
        if values:
            mean, half = mean_ci95(values)
            out.append(
                f"top-5 recovery vs {target:<12}: {mean:.2f} +/- {half:.2f}   "
                f"n = {len(values)} successful episodes"
            )
    out.append(
        f"method ceiling, top-5 vs experiment: {summary.get('method_ceiling_top_5', float('nan')):.2f}"
        f"   (a property of the data, n candidates = {n_candidates})"
    )
    return "\n".join(out)


# --- running ------------------------------------------------------------


def _dataset(args: argparse.Namespace) -> tuple[Path, str | None]:
    """Return the CSV path and the antibody restriction for ``--dataset``."""
    if args.dataset == "real":
        return REAL_DATASET, "VRC01"
    return SYNTHETIC_DATASET, None


def real_episode(args: argparse.Namespace, seed: int) -> Episode:
    """Run one real-model episode. Costs money."""
    path, antibody = _dataset(args)
    env = make_environment(args.budget, path=path, seed=seed, antibody=antibody)
    return asyncio.run(
        run_episode(
            budget=args.budget,
            seed=seed,
            model=args.model,
            max_turns=args.max_turns,
            env=env,
            use_structure=args.structure == "on",
        )
    )


def scripted_episode(args: argparse.Namespace, seed: int) -> Episode:
    """Run one scripted episode through the same path at zero cost."""
    path, antibody = _dataset(args)
    env = make_environment(args.budget, path=path, seed=seed, antibody=antibody)
    started = time.monotonic()
    episode = run_scripted_episode(env, use_structure=args.structure == "on")
    episode.wall_seconds = round(time.monotonic() - started, 3)
    return episode


def run_batch(args: argparse.Namespace, episode_fn: EpisodeFn) -> list[Episode]:
    """Run the seeds that are not yet finished, under the cost cap.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.
    episode_fn : callable
        ``(args, seed) -> Episode``; the real or the scripted runner.

    Returns
    -------
    list of Episode
        Every finished episode for the requested seeds, resumed ones included.
    """
    out = Path(args.out)
    _check_config(out, args)
    wanted = list(range(args.seed_start, args.seed_start + args.episodes))
    finished = load_finished(out)
    costs = [r.get("cost_usd") or 0.0 for r in finished.values()]

    skipped = [s for s in wanted if s in finished]
    if skipped:
        print(f"resuming: {len(skipped)} of {len(wanted)} seeds already finished, skipping them")

    consecutive_errors = 0
    for seed in wanted:
        if seed in finished:
            continue
        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            print(f"STOP before seed {seed}: {consecutive_errors} errors in a row; fix the cause first.")
            break
        if not may_start_next(costs, args.max_cost_usd):
            print(
                f"STOP before seed {seed}: running total ${sum(costs):.4f} plus the mean "
                f"${sum(costs) / len(costs):.4f} would exceed --max-cost-usd "
                f"${args.max_cost_usd:.2f}. Re-run the same command to resume."
            )
            break
        try:
            episode = episode_fn(args, seed)
        except Exception as exc:  # a failed call is a result to record, not a crash
            episode = Episode(
                budget=args.budget,
                seed=seed,
                model=args.model,
                use_structure=args.structure == "on",
                stop_reason="error",
                usage={"error": f"{type(exc).__name__}: {str(exc)[:300]}"},
            )
            consecutive_errors += 1
        else:
            consecutive_errors = 0
        cost = 0.0 if args.dry_run else cost_usd(episode.usage.get("usage"), args.model)
        record = episode_record(episode, args, cost)
        with (out / EPISODES_FILE).open("a") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
            handle.flush()
        finished[seed] = record
        costs.append(cost)
        if not args.dry_run and not episode.usage.get("usage") and episode.stop_reason != "error":
            print(
                "STOP: the SDK reported no token usage for this episode, so cost is unknown "
                "and --max-cost-usd cannot protect you. Check your usage page."
            )
            break
        print(
            f"seed {seed:>4}  {episode.stop_reason:<10} cost ${cost:.4f}   "
            f"running total ${sum(costs):.4f} / ${args.max_cost_usd:.2f}   "
            f"({len(costs)} episodes)"
        )

    return [record_to_episode(finished[s]) for s in wanted if s in finished]


# --- command line -------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--structure", choices=["on", "off"], default="off")
    parser.add_argument("--budget", type=int, required=True, help="trials the agent may spend")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument("--out", required=True, help="run folder, normally under runs/")
    parser.add_argument("--dry-run", action="store_true", help="scripted agents, zero cost, no key")
    return parser


def require_api_key() -> None:
    """Exit with a clear message unless ``ANTHROPIC_API_KEY`` is set.

    The key is read from the environment, loading ``.env`` first if
    python-dotenv is installed. Its value is never printed.

    Raises
    ------
    SystemExit
        With code 2 if the key is missing or empty.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "ANTHROPIC_API_KEY is not set. Put it in the environment or in a .env file "
            "(never commit it), or use --dry-run to run the scripted agents at zero cost."
        )


def main(argv: list[str] | None = None) -> None:
    """Entry point: validate, run the batch, print the summary."""
    args = build_parser().parse_args(argv)
    if args.dry_run:
        args.model = SCRIPTED_MODEL
    else:
        require_api_key()
        if args.model not in PRICES_USD_PER_MTOK:
            sys.exit(
                f"no price for model {args.model!r}; add it to PRICES_USD_PER_MTOK "
                "so the cost cap can work."
            )

    episode_fn: EpisodeFn = scripted_episode if args.dry_run else real_episode
    episodes = run_batch(args, episode_fn)

    path, antibody = _dataset(args)
    _public, truth = load_dataset(path, antibody=antibody)
    label = (
        f"dataset={args.dataset} structure={args.structure} budget={args.budget} "
        f"model={args.model}{' (DRY RUN, scripted)' if args.dry_run else ''}"
    )
    if args.dataset == "real" and args.structure == "on":
        label += "   [structure features: homology model]"
    print("\n" + report(episodes, truth, len(truth.values), label))


if __name__ == "__main__":
    main()
