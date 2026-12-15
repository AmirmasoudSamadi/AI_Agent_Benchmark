"""The VRC01 rows must map onto the homology model, all 22 of them.

The part that needs the structure file skips, not fails, when the file is absent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fe_agent_bench.structure import load_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "structures" / "vrc01_truncated.pdb"
MAP = ROOT / "data" / "residue_map.csv"
DATASET = ROOT / "data" / "vrc01_alanine_scan.csv"


def test_all_22_vrc01_rows_are_in_the_map() -> None:
    """Every VRC01 mutation has an entry, and only VRC01 mutations do."""
    mapping = pd.read_csv(MAP)
    ids = pd.read_csv(DATASET, usecols=["mutation_id", "antibody"])
    expected = set(ids.loc[ids["antibody"] == "VRC01", "mutation_id"])
    assert len(mapping) == 22
    assert set(mapping["mutation_id"]) == expected


def test_chain_follows_the_numbering_rule() -> None:
    """Heavy chain numbering is at most 522; the light chain starts at 525."""
    mapping = pd.read_csv(MAP)
    heavy = mapping["resseq"] <= 522
    assert (mapping.loc[heavy, "chain"] == "B").all()
    assert (mapping.loc[~heavy, "chain"] == "C").all()


@pytest.mark.skipif(not MODEL.exists(), reason="homology model not present")
def test_residue_names_match_the_model() -> None:
    """At each mapped position the model's residue name equals wt_resname."""
    mapping = pd.read_csv(MAP)
    names = pd.read_csv(DATASET, usecols=["mutation_id", "wt_resname"]).set_index("mutation_id")
    model = load_model(MODEL)
    for row in mapping.itertuples():
        residue = model[row.chain][(" ", int(row.resseq), " ")]
        assert residue.get_resname() == names.loc[row.mutation_id, "wt_resname"], row.mutation_id
