"""Score one scripted policy with and without the free structure tool.

The policy (``fe_agent_bench.scripted``) is the same in both conditions; only the
order in which mutations are screened differs. Runs entirely on the replay cache:
no model, no API key, no cost.

``--dataset synthetic`` (default) runs on the fixture, where the structural
columns are informative *by construction*. A win there shows that the machinery
works, not that structure helps.

``--dataset real`` runs on the VRC01 rows only (22 mutations), the only rows with a
structure, with features from a homology model. Both conditions use the same 22
candidates. Nothing is tuned against these results.
"""

from __future__ import annotations

import argparse
import math

from fe_agent_bench.environment import (
    REAL_DATASET,
    SYNTHETIC_DATASET,
    load_dataset,
    make_environment,
)
from fe_agent_bench.metrics import score_episode
from fe_agent_bench.scripted import run_scripted_episode

N_SEEDS = 20

#: Budgets are in trials; five trials is a full calculation. 290 is 58 mutations at
#: five trials, 110 is 22 mutations at five trials: full enumeration in each case.
DEFAULT_BUDGETS = {"synthetic": [20, 40, 80, 150, 290], "real": [10, 20, 40, 60, 110]}


def _mean_ci(values: list[float]) -> tuple[float, float]:
    """Return the mean and the half-width of a 95% normal confidence interval."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, 1.96 * sd / math.sqrt(n)


def main() -> None:
    """Sweep budgets and print both conditions side by side."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--budgets", type=int, nargs="+")
    args = parser.parse_args()

    path = REAL_DATASET if args.dataset == "real" else SYNTHETIC_DATASET
    antibody = "VRC01" if args.dataset == "real" else None
    budgets = args.budgets or DEFAULT_BUDGETS[args.dataset]
    _public, truth = load_dataset(path, antibody=antibody)
    n = len(truth.values)

    label = "homology model" if args.dataset == "real" else "synthetic structural columns"
    print(f"dataset: {args.dataset}   n candidates = {n}   structure: {label}")
    print(f"seeds per cell: {args.seeds}   95% CI shown as +/-   k = 5")
    print(f"method ceiling vs experiment, top-5 on these {n}: {truth.method_ceiling(5):.2f}\n")

    header = (
        f"{'budget':>6}  {'target':<13}{'no structure':>16}{'with structure':>18}"
        f"{'difference':>16}"
    )
    print(header)
    print("-" * len(header))

    for budget in budgets:
        cells: dict[tuple[str, bool], list[float]] = {}
        for use_structure in (False, True):
            for seed in range(args.seeds):
                env = make_environment(budget, path=path, seed=seed, antibody=antibody)
                row = score_episode(run_scripted_episode(env, use_structure), truth)
                for target in ("computed", "experimental"):
                    cells.setdefault((target, use_structure), []).append(
                        row[f"top_5_recovery_{target}"]
                    )

        for target in ("computed", "experimental"):
            without, with_ = cells[(target, False)], cells[(target, True)]
            paired = [b - a for a, b in zip(without, with_)]
            m0, c0 = _mean_ci(without)
            m1, c1 = _mean_ci(with_)
            md, cd = _mean_ci(paired)
            print(
                f"{budget:>6}  {target:<13}"
                f"{m0:>9.2f} +/-{c0:<4.2f}"
                f"{m1:>11.2f} +/-{c1:<4.2f}"
                f"{md:>+9.2f} +/-{cd:<4.2f}"
            )
        print()


if __name__ == "__main__":
    main()
