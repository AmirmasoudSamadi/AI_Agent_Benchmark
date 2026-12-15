"""Tests for ``fe_agent_bench.structure``.

The geometry tests use a hand-built complex so they run without any real
structure file. The tests on the real homology model skip, not fail, when that
file is absent, because it is not distributed.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from Bio.PDB import PDBParser

from fe_agent_bench.structure import (
    burial,
    features_for,
    load_model,
    n_contacts,
    sasa_tables,
)

REAL_MODEL = Path(__file__).resolve().parents[1] / "structures" / "vrc01_truncated.pdb"

#: Atom offsets of one alanine, in angstroms from its CA.
_ALA = [
    ("N", "N", -0.5, 1.3, 0.0),
    ("CA", "C", 0.0, 0.0, 0.0),
    ("C", "C", 1.5, 0.0, 0.0),
    ("O", "O", 2.1, 1.0, 0.0),
    ("CB", "C", -0.5, -0.8, 1.2),
]


def _residue_lines(serial: int, chain: str, resseq: int, x: float, resname: str = "ALA"):
    lines = []
    for name, element, dx, dy, dz in _ALA:
        # PDB columns: serial 7-11, atom name 13-16, residue 18-20, chain 22,
        # resseq 23-26, coordinates from column 31, element 77-78.
        lines.append(
            f"ATOM  {serial:5d} {' ' + name:<4} {resname:>3} {chain}{resseq:4d}    "
            f"{x + dx:8.3f}{dy:8.3f}{dz:8.3f}  1.00  0.00          {element:>2}"
        )
        serial += 1
    return lines


def _toy_model():
    """gp120 residue at the origin; antibody B touching it; antibody C near B only."""
    lines = []
    lines += _residue_lines(1, "A", 1, 0.0)
    lines += _residue_lines(6, "B", 10, 3.5)
    lines += _residue_lines(11, "C", 20, 7.5)
    lines.append("END")
    structure = PDBParser(QUIET=True).get_structure("toy", io.StringIO("\n".join(lines)))
    return next(structure.get_models())


def test_n_contacts_counts_only_gp120_residues() -> None:
    """B touches the one gp120 residue; C touches only B, which must not count."""
    model = _toy_model()
    assert n_contacts(model, "B", 10) == 1
    assert n_contacts(model, "C", 20) == 0


def test_n_contacts_rejects_a_gp120_residue() -> None:
    """Contacts are defined for antibody residues only."""
    with pytest.raises(ValueError):
        n_contacts(_toy_model(), "A", 1)


def test_cutoff_changes_the_count() -> None:
    """A tiny cutoff finds no contact even for the touching residue."""
    assert n_contacts(_toy_model(), "B", 10, cutoff=0.5) == 0


def test_burial_is_higher_for_the_residue_gp120_covers() -> None:
    """The residue next to gp120 loses more surface than the one that is not."""
    tables = sasa_tables(_toy_model())
    near, far = burial(tables, "B", 10), burial(tables, "C", 20)
    assert 0.0 <= far <= 1.0 and 0.0 <= near <= 1.0
    assert near > far


def test_burial_is_zero_for_an_antibody_with_no_partner() -> None:
    """Remove gp120 and nothing is lost on binding."""
    lines = _residue_lines(1, "B", 10, 0.0) + _residue_lines(6, "C", 20, 30.0) + ["END"]
    model = next(
        PDBParser(QUIET=True).get_structure("x", io.StringIO("\n".join(lines))).get_models()
    )
    # No chain A at all: the complex and the antibody alone are the same set of atoms.
    tables = sasa_tables(model)
    assert burial(tables, "B", 10) == pytest.approx(0.0, abs=1e-9)


def test_burial_of_an_unknown_residue_raises() -> None:
    """Asking for a residue that is not an antibody amino acid is an error."""
    tables = sasa_tables(_toy_model())
    with pytest.raises(KeyError):
        burial(tables, "B", 999)


def test_features_for_keeps_input_order() -> None:
    """One row per requested residue, in order, with both features."""
    rows = features_for(_toy_model(), [("C", 20), ("B", 10)])
    assert [(r["chain"], r["resseq"]) for r in rows] == [("C", 20), ("B", 10)]
    assert set(rows[0]) == {"chain", "resseq", "burial", "n_contacts"}


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="homology model not present")
def test_real_model_features_are_in_range() -> None:
    """On the real model every feature is in range and binding buries something."""
    model = load_model(REAL_MODEL)
    rows = features_for(model, [("B", 345), ("B", 404), ("C", 549)])
    assert all(0.0 <= r["burial"] <= 1.0 for r in rows)
    assert all(r["n_contacts"] >= 0 for r in rows)
    assert max(r["burial"] for r in rows) > 0.5


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="homology model not present")
def test_glycans_are_not_treated_as_antibody() -> None:
    """The model labels gp120 glycans as chain C; they must not count as antibody."""
    model = load_model(REAL_MODEL)
    in_complex, alone = sasa_tables(model)
    assert all(key[0] in ("B", "C") for key in alone)
    assert all(key[1] < 700 for key in alone), "a glycan (residue 733+) leaked in"
