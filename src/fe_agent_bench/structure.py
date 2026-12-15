"""Structural features of an antibody residue, from coordinates only.

Everything here is a function of a structure. Nothing in this module reads, or
may read, an energy: not ``ddg_computed``, not ``ddg_experimental``. The tests
enforce that, because a feature built from the answer would make any
with-structure comparison meaningless.

Conventions, fixed by the homology model this was written for
(``structures/vrc01_truncated.pdb``):

* chain ``A`` is gp120; chains ``B`` and ``C`` are the antibody heavy and light
  chains;
* **gp120 glycans carry the chain label of the light chain.** The model's NAG
  residues are bonded to gp120 asparagines but are labelled chain ``C``. They are
  therefore identified by being hetero residues, not by chain letter;
* **antibody** means the standard amino-acid residues of chains ``B`` and ``C``;
* waters are ignored everywhere.

These are results on a homology model, not on a crystal structure.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

from Bio.PDB import NeighborSearch, PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.SASA import ShrakeRupley

ANTIBODY_CHAINS = ("B", "C")
PARTNER_CHAIN = "A"

#: Distance, in angstroms, within which two heavy atoms count as in contact.
CONTACT_CUTOFF = 4.5

WATER_NAMES = frozenset({"HOH", "WAT", "H2O"})

ResidueKey = tuple[str, int]


def load_model(path: Path | str):
    """Parse the first model of a PDB file.

    Parameters
    ----------
    path : Path or str
        PDB file.

    Returns
    -------
    Bio.PDB.Model.Model
        The first model.
    """
    structure = PDBParser(QUIET=True).get_structure("s", str(path))
    return next(structure.get_models())


def _is_water(residue) -> bool:
    return residue.get_resname().strip() in WATER_NAMES


def _is_antibody_residue(chain_id: str, residue) -> bool:
    return chain_id in ANTIBODY_CHAINS and is_aa(residue, standard=True)


def _keep_only(model, keep: Callable[[str, object], bool]):
    """Return a copy of ``model`` holding only residues for which ``keep`` is true."""
    clone = copy.deepcopy(model)
    for chain in list(clone):
        for residue in list(chain):
            if not keep(chain.id, residue):
                chain.detach_child(residue.id)
        if len(chain) == 0:
            clone.detach_child(chain.id)
    return clone


def _antibody_sasa(model, keep: Callable[[str, object], bool]) -> dict[ResidueKey, float]:
    """Solvent-accessible area of each antibody residue, within the kept atoms."""
    clone = _keep_only(model, keep)
    ShrakeRupley(probe_radius=1.4, n_points=100).compute(clone, level="R")
    return {
        (chain.id, residue.id[1]): float(residue.sasa)
        for chain in clone
        for residue in chain
        if _is_antibody_residue(chain.id, residue)
    }


def sasa_tables(model) -> tuple[dict[ResidueKey, float], dict[ResidueKey, float]]:
    """Compute antibody-residue surface areas in the complex and with gp120 removed.

    Parameters
    ----------
    model : Bio.PDB.Model.Model
        The complex.

    Returns
    -------
    in_complex : dict
        ``(chain, resseq) -> SASA`` with gp120 and its glycans present. Waters
        are removed.
    alone : dict
        The same residues with gp120 and its glycans removed, so only the
        antibody amino acids remain.
    """
    in_complex = _antibody_sasa(model, lambda _chain, r: not _is_water(r))
    alone = _antibody_sasa(model, _is_antibody_residue)
    return in_complex, alone


def burial(
    tables: tuple[dict[ResidueKey, float], dict[ResidueKey, float]],
    chain_id: str,
    resseq: int,
) -> float:
    """Fraction of an antibody residue's surface lost on binding gp120.

    Defined as ``1 - rSASA(complex) / rSASA(antibody alone)``, clipped to
    ``[0, 1]``. Relative SASA is SASA divided by a maximum that depends only on
    the residue type, so for one and the same residue that maximum cancels and
    the ratio of relative areas equals the ratio of absolute areas, which is
    what is computed. A residue with no exposed surface even alone has nothing
    to lose and returns 0.0.

    Parameters
    ----------
    tables : tuple of dict
        The output of :func:`sasa_tables`.
    chain_id : str
        Antibody chain, ``B`` or ``C``.
    resseq : int
        Residue number in the model.

    Returns
    -------
    float
        Between 0.0 (unchanged by binding) and 1.0 (fully buried by gp120).

    Raises
    ------
    KeyError
        If the residue is not an antibody amino acid in the tables.
    """
    in_complex, alone = tables
    key = (chain_id, resseq)
    if key not in alone:
        raise KeyError(f"no antibody residue {chain_id}{resseq}")
    if alone[key] < 1e-6:
        return 0.0
    return float(min(1.0, max(0.0, 1.0 - in_complex[key] / alone[key])))


def n_contacts(
    model,
    chain_id: str,
    resseq: int,
    cutoff: float = CONTACT_CUTOFF,
) -> int:
    """Count gp120 residues touching an antibody residue.

    Rule: the number of chain-``A`` amino-acid residues having any heavy atom
    within ``cutoff`` angstroms (default 4.5) of any heavy atom of the antibody
    residue. The other antibody chain is not counted, and neither are glycans or
    waters: only gp120 amino acids.

    Parameters
    ----------
    model : Bio.PDB.Model.Model
        The complex.
    chain_id : str
        Antibody chain of the residue, ``B`` or ``C``.
    resseq : int
        Residue number in the model.
    cutoff : float, optional
        Contact distance in angstroms.

    Returns
    -------
    int
        Number of distinct gp120 residues in contact.

    Raises
    ------
    ValueError
        If ``chain_id`` is not an antibody chain.
    KeyError
        If the residue does not exist.
    """
    if chain_id not in ANTIBODY_CHAINS:
        raise ValueError(f"{chain_id!r} is not an antibody chain {ANTIBODY_CHAINS}")
    residue = model[chain_id][(" ", resseq, " ")]
    partner_atoms = [
        atom
        for res in model[PARTNER_CHAIN]
        if is_aa(res, standard=True)
        for atom in res
        if atom.element != "H"
    ]
    search = NeighborSearch(partner_atoms)
    touching: set[tuple] = set()
    for atom in residue:
        if atom.element == "H":
            continue
        for hit in search.search(atom.coord, cutoff, level="R"):
            touching.add(hit.id)
    return len(touching)


def features_for(
    model,
    residues: list[tuple[str, int]],
) -> list[dict[str, float | int | str]]:
    """Compute both features for a list of antibody residues.

    Parameters
    ----------
    model : Bio.PDB.Model.Model
        The complex.
    residues : list of (str, int)
        ``(chain, resseq)`` pairs.

    Returns
    -------
    list of dict
        One dictionary per residue with ``chain``, ``resseq``, ``burial`` and
        ``n_contacts``, in the input order.
    """
    tables = sasa_tables(model)
    return [
        {
            "chain": chain,
            "resseq": resseq,
            "burial": round(burial(tables, chain, resseq), 4),
            "n_contacts": n_contacts(model, chain, resseq),
        }
        for chain, resseq in residues
    ]
