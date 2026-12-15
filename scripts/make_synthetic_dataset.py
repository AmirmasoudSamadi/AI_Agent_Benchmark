"""Generate a synthetic dataset with the same schema as the real one.

Purpose: exercise the agent, the tools and the metrics without depending on
real data. The schema matches ``data/vrc01_alanine_scan.csv`` exactly, so real
data can be swapped back in by changing a path and nothing else.

The numbers are invented, but not arbitrarily. Three properties are built in
deliberately, because without them the benchmark cannot measure what it claims:

1. **Computed tracks experiment well, but not perfectly.** Correlation is about
   0.83 and the top-5 ceiling against experiment is about 0.6. On the real data
   the ceiling is 0.2, so even a flawless agent scores near zero and every
   policy looks alike. Scoring against the computed values has ceiling 1.0 either
   way.
2. **The convergence flag carries signal.** Roughly one row in six is marked
   not converged, and those rows are genuinely less accurate. An agent that
   treats a non-converged number as fact should therefore do worse — which is
   what makes "does it use the convergence flag" a measurable question.
3. **Hotspots are separated from the pack.** A handful of mutations sit well
   above the rest, so the top-5 is a real target rather than a coin flip.

4. **Structural features are informative by construction.** ``burial`` and
   ``n_contacts`` are generated as noisy functions of the experimental value, so
   a policy that uses them is *guaranteed* to have something to find. That makes
   a with/without-structure comparison on this file a test of the machinery, not
   evidence that structure helps. On real data the features would come from PDB
   structures and would be independent of the experimental column.

Nothing here is a scientific claim. It is a test fixture.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 58
ANTIBODIES = ["SYN-A", "SYN-B", "SYN-C"]

#: Wild-type residues to draw from, with the class each one implies.
RESIDUES = {
    "TRP": "aromatic",
    "TYR": "aromatic",
    "PHE": "aromatic",
    "GLY": "glycine",
    "ALA": "standard",
    "VAL": "standard",
    "LEU": "standard",
    "ILE": "standard",
    "THR": "standard",
    "SER": "standard",
    "ASN": "standard",
    "GLN": "standard",
}

THREE_TO_ONE = {
    "TRP": "W", "TYR": "Y", "PHE": "F", "GLY": "G", "ALA": "A", "VAL": "V",
    "LEU": "L", "ILE": "I", "THR": "T", "SER": "S", "ASN": "N", "GLN": "Q",
}

#: How many mutations are strong binders-disruptors ("hotspots").
N_HOTSPOTS = 8

#: Share of rows marked not converged.
UNCONVERGED_FRACTION = 0.17

#: Error of the computed value against experiment, converged vs not.
SIGMA_CONVERGED = 0.30
SIGMA_UNCONVERGED = 1.20


def build(seed: int = 20261214) -> pd.DataFrame:
    """Generate the synthetic table.

    Parameters
    ----------
    seed : int, optional
        Seed, so the file is reproducible.

    Returns
    -------
    pandas.DataFrame
        One row per mutation, in the real dataset's schema.
    """
    rng = np.random.default_rng(seed)

    resnames = rng.choice(list(RESIDUES), size=N_ROWS)
    antibodies = rng.choice(ANTIBODIES, size=N_ROWS)
    positions = rng.choice(np.arange(27, 120), size=N_ROWS, replace=False)

    # Experimental truth: most mutations barely matter, a few matter a lot.
    experimental = np.abs(rng.normal(0.0, 0.55, size=N_ROWS))
    hotspots = rng.choice(N_ROWS, size=N_HOTSPOTS, replace=False)
    experimental[hotspots] += rng.uniform(1.8, 4.2, size=N_HOTSPOTS)

    # Convergence, and the accuracy that goes with it.
    n_unconverged = int(round(N_ROWS * UNCONVERGED_FRACTION))
    converged = np.ones(N_ROWS, dtype=bool)
    converged[rng.choice(N_ROWS, size=n_unconverged, replace=False)] = False

    sigma = np.where(converged, SIGMA_CONVERGED, SIGMA_UNCONVERGED)
    computed = experimental + rng.normal(0.0, sigma)

    # Reported uncertainty: honest about which rows are shaky.
    sem = np.where(
        converged,
        rng.uniform(0.08, 0.32, size=N_ROWS),
        rng.uniform(0.45, 0.95, size=N_ROWS),
    )

    censored = np.zeros(N_ROWS, dtype=bool)
    censored[rng.choice(N_ROWS, size=4, replace=False)] = True

    # Structural features, drawn last so every column above is unchanged. They
    # are noisy functions of the experimental value: hotspots tend to be more
    # buried and better connected. That is built in so the structure tool has
    # something to find; see the module docstring.
    burial = np.clip(0.30 + 0.13 * experimental + rng.normal(0.0, 0.15, N_ROWS), 0.0, 1.0)
    n_contacts = np.clip(np.round(4 + 10 * burial + rng.normal(0.0, 2.0, N_ROWS)), 0, None)

    mutation_ids = [
        f"{ab}_{THREE_TO_ONE[res]}{pos}A"
        for ab, res, pos in zip(antibodies, resnames, positions)
    ]

    return pd.DataFrame(
        {
            "mutation_id": mutation_ids,
            "antibody": antibodies,
            "position": positions,
            "wt_resname": resnames,
            "ddg_computed": np.round(computed, 3),
            "ddg_computed_sem": np.round(sem, 3),
            "n_trials": 5,
            "converged": converged,
            "residue_class": [RESIDUES[r] for r in resnames],
            "ddg_experimental": np.round(experimental, 3),
            "exp_censored": censored,
            "burial": np.round(burial, 3),
            "n_contacts": n_contacts.astype(int),
        }
    )


def main() -> None:
    """Write the synthetic dataset and report its key properties."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument(
        "--out", type=Path, default=Path("data/synthetic_alanine_scan.csv")
    )
    args = parser.parse_args()

    table = build(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    top_exp = set(table.nlargest(5, "ddg_experimental")["mutation_id"])
    top_comp = set(table.nlargest(5, "ddg_computed")["mutation_id"])
    corr = table["ddg_computed"].corr(table["ddg_experimental"])

    print(f"wrote {args.out} ({len(table)} rows)")
    print(f"  correlation computed vs experimental : {corr:.3f}")
    print(f"  ceiling on top-5 recovery            : {len(top_exp & top_comp) / 5:.2f}")
    print(f"  not converged                        : {(~table['converged']).sum()} rows")
    print(f"  censored                             : {table['exp_censored'].sum()} rows")


if __name__ == "__main__":
    main()
