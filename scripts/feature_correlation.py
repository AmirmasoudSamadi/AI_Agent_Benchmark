"""Do the structural features track the computed free energies, on the 22 VRC01 rows?

An analysis script, not feature code: it is the one place that deliberately joins
the features to ``ddg_computed``, after the features were built without it. Reports
Spearman rank correlation with a percentile bootstrap 95% interval.

Both features come from a homology model. Nothing is tuned on this output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATASET = "data/vrc01_alanine_scan.csv"
FEATURES = "data/vrc01_structure_features.csv"
N_BOOT = 10_000
SEED = 0


def bootstrap_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Spearman correlation and its percentile bootstrap 95% interval.

    Parameters
    ----------
    x, y : numpy.ndarray
        Paired observations.

    Returns
    -------
    rho, low, high : float
        The sample correlation and the 2.5th and 97.5th bootstrap percentiles.
        Resamples in which either variable is constant are dropped.
    """
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) < 2 or len(set(y[i])) < 2:
            continue
        draws.append(spearmanr(x[i], y[i]).statistic)
    low, high = np.percentile(draws, [2.5, 97.5])
    return rho, float(low), float(high)


def main() -> None:
    """Print both correlations with n stated."""
    features = pd.read_csv(FEATURES)
    energies = pd.read_csv(DATASET, usecols=["mutation_id", "ddg_computed"])
    merged = features.merge(energies, on="mutation_id", how="inner")
    n = len(merged)
    print(f"n = {n} VRC01 mutations (homology model features); "
          f"bootstrap {N_BOOT} resamples, seed {SEED}\n")
    for feature in ("burial", "n_contacts"):
        rho, low, high = bootstrap_spearman(
            merged[feature].to_numpy(), merged["ddg_computed"].to_numpy()
        )
        print(f"Spearman({feature:<10}, ddg_computed) = {rho:+.3f}   95% CI [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
