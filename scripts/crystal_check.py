"""Sanity-check the homology-model features against the 3NGB crystal structure.

Maps the VRC01 residues of the homology model onto 3NGB chains H (heavy) and L
(light) by sequence alignment, computes burial and n_contacts there with the same
code, and reports the Spearman correlation between model and crystal values.

3NGB holds four copies of the complex. The gp120 partner of chains H and L is
chosen by contact count, not assumed. Crystal chains are renamed to the model's
convention (gp120 -> A, heavy -> B, light -> C) so the same functions apply.

The alignment is declared ambiguous, and the check skipped, if the best alignments
disagree on the mapping or the sequence identity is below 90%.

Compares a homology model with the crystal it was built from. This is a sanity
check on the model, not a validation of the features.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
from scipy.stats import spearmanr

from fe_agent_bench.structure import (
    WATER_NAMES,
    burial,
    load_model,
    n_contacts,
    sasa_tables,
)

MODEL = Path("structures/vrc01_truncated.pdb")
CRYSTAL = Path("structures/3NGB.pdb")
RESIDUE_MAP = Path("data/residue_map.csv")
FEATURES = Path("data/vrc01_structure_features.csv")
CRYSTAL_HEAVY, CRYSTAL_LIGHT = "H", "L"
GP120_CANDIDATES = ("G", "A", "D", "I")
MIN_IDENTITY = 0.90
N_BOOT = 10_000
SEED = 0


def _amino_acids(chain) -> list:
    return [r for r in chain if is_aa(r, standard=True)]


def _sequence(residues) -> str:
    return "".join(seq1(r.get_resname()) for r in residues)


def pick_gp120_partner(crystal) -> tuple[str, dict[str, int]]:
    """Choose the gp120 chain that H and L actually contact.

    Parameters
    ----------
    crystal : Bio.PDB.Model.Model
        The crystal structure.

    Returns
    -------
    best : str
        The gp120 chain with the most heavy-atom contacts (within 4.5 A) to H and L.
    counts : dict
        Contact atom-pair counts per candidate gp120 chain.
    """
    from Bio.PDB import NeighborSearch

    fab = [a for c in (CRYSTAL_HEAVY, CRYSTAL_LIGHT) for r in _amino_acids(crystal[c]) for a in r]
    counts = {}
    for chain_id in GP120_CANDIDATES:
        search = NeighborSearch([a for r in _amino_acids(crystal[chain_id]) for a in r])
        counts[chain_id] = sum(len(search.search(a.coord, 4.5)) for a in fab)
    return max(counts, key=counts.get), counts


def align_chains(model_seq: str, crystal_seq: str):
    """Align a model chain to a crystal chain and report ambiguity.

    Parameters
    ----------
    model_seq, crystal_seq : str
        One-letter sequences.

    Returns
    -------
    mapping : dict or None
        Model index -> crystal index for aligned positions, or ``None`` if the
        alignment is ambiguous.
    identity : float
        Identical aligned positions over the model chain's length.
    n_distinct : int
        Number of distinct mappings among the best alignments examined.
    """
    aligner = Align.PairwiseAligner(mode="local")
    aligner.match_score, aligner.mismatch_score = 2.0, -1.0
    aligner.open_gap_score, aligner.extend_gap_score = -5.0, -1.0
    alignments = aligner.align(model_seq, crystal_seq)

    mappings = set()
    first = None
    for aln in itertools.islice(alignments, 20):
        pairs = []
        for (t0, t1), (q0, q1) in zip(*aln.aligned):
            pairs.extend(zip(range(t0, t1), range(q0, q1)))
        mappings.add(tuple(pairs))
        first = first or dict(pairs)

    same = sum(1 for m, c in (first or {}).items() if model_seq[m] == crystal_seq[c])
    identity = same / len(model_seq)
    return (first if len(mappings) == 1 else None), identity, len(mappings)


def renumbered_crystal(crystal, gp120_chain: str):
    """Rebuild the crystal as one complex in the model's chain convention.

    Heavy -> ``B`` and light -> ``C`` with amino acids renumbered 1..N, and the
    chosen gp120 copy -> ``A`` with its own numbering and glycans kept. Other
    copies and waters are dropped.

    Returns
    -------
    model : Bio.PDB.Model.Model
    order : dict
        ``{"B": [residues], "C": [residues]}``, the original antibody residues in
        order, so index i corresponds to new number i + 1.
    """
    rebuilt = Model(0)
    order: dict[str, list] = {}
    for old, new in ((CRYSTAL_HEAVY, "B"), (CRYSTAL_LIGHT, "C")):
        chain = Chain(new)
        residues = _amino_acids(crystal[old])
        order[new] = residues
        for i, residue in enumerate(residues, start=1):
            copy = residue.copy()
            copy.id = (" ", i, " ")
            chain.add(copy)
        rebuilt.add(chain)

    partner = Chain("A")
    for residue in crystal[gp120_chain]:
        if residue.get_resname().strip() in WATER_NAMES:
            continue
        partner.add(residue.copy())
    rebuilt.add(partner)
    return rebuilt, order


def bootstrap_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Spearman correlation with a percentile bootstrap 95% interval."""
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
    """Run the check, or say plainly why it was skipped."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--crystal", type=Path, default=CRYSTAL)
    args = parser.parse_args()

    homology = load_model(args.model)
    crystal = load_model(args.crystal)
    mapping_rows = pd.read_csv(RESIDUE_MAP)
    model_features = pd.read_csv(FEATURES).set_index("mutation_id")

    partner, counts = pick_gp120_partner(crystal)
    print(f"gp120 partner of H and L, by contact-atom pairs: {counts} -> {partner}")

    rebuilt, order = renumbered_crystal(crystal, partner)

    alignment = {}
    for model_chain, crystal_chain in (("B", CRYSTAL_HEAVY), ("C", CRYSTAL_LIGHT)):
        model_res = _amino_acids(homology[model_chain])
        mapping, identity, n_distinct = align_chains(
            _sequence(model_res), _sequence(order[model_chain])
        )
        print(
            f"chain {model_chain} vs crystal {crystal_chain}: identity {identity:.1%}, "
            f"{n_distinct} distinct best alignment(s) examined"
        )
        if mapping is None or identity < MIN_IDENTITY:
            print("SKIPPED: the alignment is ambiguous or too divergent to map residues.")
            sys.exit(0)
        alignment[model_chain] = (model_res[0].id[1], mapping)

    tables = sasa_tables(rebuilt)
    rows, dropped = [], []
    for r in mapping_rows.itertuples():
        first_number, mapping = alignment[r.chain]
        model_index = r.resseq - first_number
        if model_index not in mapping:
            dropped.append((r.mutation_id, "not aligned"))
            continue
        crystal_residue = order[r.chain][mapping[model_index]]
        model_name = homology[r.chain][(" ", r.resseq, " ")].get_resname()
        if crystal_residue.get_resname() != model_name:
            dropped.append((r.mutation_id, f"{model_name} in model, {crystal_residue.get_resname()} in crystal"))
            continue
        number = mapping[model_index] + 1
        rows.append(
            {
                "mutation_id": r.mutation_id,
                "model_burial": model_features.loc[r.mutation_id, "burial"],
                "crystal_burial": burial(tables, r.chain, number),
                "model_n_contacts": model_features.loc[r.mutation_id, "n_contacts"],
                "crystal_n_contacts": n_contacts(rebuilt, r.chain, number),
            }
        )

    frame = pd.DataFrame(rows)
    print(f"\nmapped {len(frame)} of {len(mapping_rows)} residues onto the crystal")
    for mutation_id, why in dropped:
        print(f"  dropped {mutation_id}: {why}")
    print(frame.round(3).to_string(index=False))

    print(f"\nSpearman, homology model vs crystal, n = {len(frame)}  (bootstrap {N_BOOT}, seed {SEED})")
    for feature in ("burial", "n_contacts"):
        rho, low, high = bootstrap_ci(
            frame[f"model_{feature}"].to_numpy(), frame[f"crystal_{feature}"].to_numpy()
        )
        print(f"  {feature:<10} rho = {rho:+.3f}   95% CI [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
