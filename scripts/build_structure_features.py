"""Build ``data/vrc01_structure_features.csv`` from the homology model.

Inputs are the residue map and the structure. **The dataset of energies is never
opened by this script**, so no energy can reach a feature. The output carries
``mutation_id, burial, n_contacts`` and no energies, which is why it may be
committed while the structure itself is not.

Every number here is from a homology model, not a crystal structure.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from fe_agent_bench.structure import features_for, load_model

RESIDUE_MAP = Path("data/residue_map.csv")
STRUCTURE = Path("structures/vrc01_truncated.pdb")
OUT = Path("data/vrc01_structure_features.csv")


def main() -> None:
    """Compute the features for every mapped mutation and write them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residue-map", type=Path, default=RESIDUE_MAP)
    parser.add_argument("--structure", type=Path, default=STRUCTURE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    mapping = pd.read_csv(args.residue_map)
    model = load_model(args.structure)
    computed = features_for(model, list(zip(mapping["chain"], mapping["resseq"])))

    out = pd.DataFrame(
        {
            "mutation_id": mapping["mutation_id"],
            "burial": [f["burial"] for f in computed],
            "n_contacts": [f["n_contacts"] for f in computed],
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out} ({len(out)} rows)")
    print(f"sha256 {digest}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
