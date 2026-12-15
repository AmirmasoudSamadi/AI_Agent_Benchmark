"""Build ``data/vrc01_alanine_scan.csv`` from the lambda-dynamics results workbook.

The source workbook is not redistributed with this repository. Point ``--source`` at
a local copy to regenerate the CSV.

Notes
-----
The sheet ``All- Glycan Present`` holds one row per mutation (58 rows) with the
consensus CHARMM lambda-dynamics result used in the manuscript, alongside the
experimental reference value in the ``Database`` column.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SHEET = "All- Glycan Present"
ANTIBODY_SHEET = "All"

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

AROMATIC = {"PHE", "TRP", "TYR"}

#: Trials contributing to each reported value. Fixed by the production protocol
#: (five independent trials per leg); the workbook reports only the propagated
#: uncertainty, not the per-trial count.
N_TRIALS = 5


def residue_class(wt_resname: str) -> str:
    """Classify a wild-type residue.

    Parameters
    ----------
    wt_resname : str
        Three-letter wild-type residue name.

    Returns
    -------
    str
        One of ``aromatic``, ``glycine`` or ``standard``.

    Notes
    -----
    The ``glycan-contacting`` class from the project plan is not derivable from
    the workbook alone and is therefore not assigned here.
    """
    if wt_resname == "GLY":
        return "glycine"
    if wt_resname in AROMATIC:
        return "aromatic"
    return "standard"


def build(source: Path) -> pd.DataFrame:
    """Read the workbook and return the benchmark table.

    Parameters
    ----------
    source : Path
        Path to the lambda-dynamics results workbook.

    Returns
    -------
    pandas.DataFrame
        One row per mutation, in the schema documented in ``data/README.md``.
    """
    raw = pd.read_excel(source, sheet_name=SHEET, header=1)
    raw = raw.dropna(subset=["Mutation"]).reset_index(drop=True)

    labels = pd.read_excel(source, sheet_name=ANTIBODY_SHEET, header=None)
    antibody = labels.iloc[2 : 2 + len(raw), 0].ffill().reset_index(drop=True)

    wt_one = raw["Mutation"].str[0]
    wt_resname = wt_one.map(ONE_TO_THREE)
    if wt_resname.isna().any():
        bad = raw.loc[wt_resname.isna(), "Mutation"].tolist()
        raise ValueError(f"unrecognised wild-type residue codes: {bad}")

    mutant_one = raw["Alanine"].str[0]
    site = raw["Residue Number"].astype(str).str.strip()

    out = pd.DataFrame(
        {
            "mutation_id": antibody + "_" + wt_one + site.str[1:] + mutant_one,
            "antibody": antibody,
            "position": raw["Mutation"].str[1:].astype(int),
            "wt_resname": wt_resname,
            "ddg_computed": raw["DDG"].astype(float).round(6),
            "ddg_computed_sem": raw["Uncertainty"].astype(float).round(6),
            "n_trials": N_TRIALS,
            "converged": True,
            "residue_class": wt_resname.map(residue_class),
            "ddg_experimental": raw["Database"].astype(float),
            "exp_censored": False,
        }
    )

    if out["mutation_id"].duplicated().any():
        dupes = out.loc[out["mutation_id"].duplicated(keep=False), "mutation_id"].tolist()
        raise ValueError(f"duplicate mutation_id values: {dupes}")
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("data/vrc01_alanine_scan.csv")
    )
    args = parser.parse_args()

    table = build(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    rmse = ((table["ddg_computed"] - table["ddg_experimental"]) ** 2).mean() ** 0.5
    print(f"wrote {args.out} ({len(table)} rows); RMSE vs experiment = {rmse:.6f}")


if __name__ == "__main__":
    main()
