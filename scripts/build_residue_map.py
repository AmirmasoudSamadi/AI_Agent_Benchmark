"""Map the VRC01 mutations onto residues of the homology model.

Writes ``data/residue_map.csv`` with ``mutation_id, chain, resseq``.

The real dataset's ``position`` column is the model's sequential residue number
for the VRC01 rows. The chain follows from the numbering: heavy chain is 299-420
(chain B) and the light chain starts at 525 (chain C), so ``position <= 522`` is
chain B.

This script reads only the identifying columns of the dataset. It never loads an
energy column, and the residue map it writes carries none.

Exits non-zero, writing nothing, if any row fails to map.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from fe_agent_bench.structure import load_model

DATASET = Path("data/vrc01_alanine_scan.csv")
STRUCTURE = Path("structures/vrc01_truncated.pdb")
OUT = Path("data/residue_map.csv")
HEAVY_LIGHT_BOUNDARY = 522
ANTIBODY = "VRC01"

#: The only dataset columns this script is allowed to read.
IDENTITY_COLUMNS = ["mutation_id", "antibody", "position", "wt_resname"]


def build_map(dataset: Path, structure: Path) -> tuple[pd.DataFrame, list[str]]:
    """Map each VRC01 row to a model residue and verify its residue name.

    Parameters
    ----------
    dataset : Path
        Real dataset CSV.
    structure : Path
        Homology model PDB.

    Returns
    -------
    mapped : pandas.DataFrame
        ``mutation_id, chain, resseq`` for rows that mapped.
    failures : list of str
        One line per row that did not map or whose residue name disagreed.
    """
    rows = pd.read_csv(dataset, usecols=IDENTITY_COLUMNS)
    rows = rows[rows["antibody"] == ANTIBODY].reset_index(drop=True)
    model = load_model(structure)

    mapped, failures = [], []
    for row in rows.itertuples():
        chain = "B" if int(row.position) <= HEAVY_LIGHT_BOUNDARY else "C"
        key = (" ", int(row.position), " ")
        if chain not in model or key not in model[chain]:
            failures.append(f"{row.mutation_id}: no residue {chain}{row.position} in the model")
            continue
        resname = model[chain][key].get_resname()
        if resname != row.wt_resname:
            failures.append(
                f"{row.mutation_id}: model has {resname} at {chain}{row.position}, "
                f"dataset says {row.wt_resname}"
            )
            continue
        mapped.append({"mutation_id": row.mutation_id, "chain": chain, "resseq": int(row.position)})
    return pd.DataFrame(mapped), failures


def main() -> None:
    """Build the map, or stop and say why."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--structure", type=Path, default=STRUCTURE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    mapped, failures = build_map(args.dataset, args.structure)
    total = len(mapped) + len(failures)
    print(f"mapped {len(mapped)} of {total} {ANTIBODY} rows")
    if failures:
        print("STOP: the mapping did not succeed. Nothing was written.")
        for line in failures:
            print(f"  - {line}")
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
