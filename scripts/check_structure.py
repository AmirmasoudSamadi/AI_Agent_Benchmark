"""Describe a structure file: checksum, chains, residue ranges, sequences.

Prints what is needed to record the provenance of a structure in
``data/README.md``. Deliberately prints nothing from REMARK lines: they can carry
local file paths, which must not be copied into the repository.

Usage
-----
    python scripts/check_structure.py [path/to/structure.pdb]
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

DEFAULT_PATH = Path("structures/vrc01_truncated.pdb")


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path: Path) -> dict[str, object]:
    """Summarise the chains of a structure.

    Parameters
    ----------
    path : Path
        PDB file.

    Returns
    -------
    dict
        ``sha256``, and per chain: residue range, amino-acid count, one-letter
        sequence, and counts of hetero residues by name.
    """
    structure = PDBParser(QUIET=True).get_structure("s", str(path))
    model = next(structure.get_models())
    chains: dict[str, dict[str, object]] = {}
    for chain in model:
        protein = [r for r in chain if is_aa(r, standard=True)]
        hetero = Counter(r.get_resname() for r in chain if r.id[0] != " ")
        numbers = [r.id[1] for r in protein]
        chains[chain.id] = {
            "first": min(numbers) if numbers else None,
            "last": max(numbers) if numbers else None,
            "n_residues": len(protein),
            "contiguous": bool(numbers) and numbers == list(range(numbers[0], numbers[-1] + 1)),
            "sequence": "".join(seq1(r.get_resname()) for r in protein),
            "hetero": dict(hetero),
        }
    return {"sha256": sha256(path), "chains": chains}


def main() -> None:
    """Print the description of one structure file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()

    info = describe(args.path)
    print(f"file    : {args.path.name}")
    print(f"sha256  : {info['sha256']}")
    for chain_id, c in info["chains"].items():  # type: ignore[union-attr]
        print(
            f"\nchain {chain_id}: residues {c['first']}-{c['last']} "
            f"({c['n_residues']} amino acids, contiguous={c['contiguous']})"
        )
        if c["hetero"]:
            print(f"  hetero: {c['hetero']}")
        print(f"  sequence: {c['sequence']}")


if __name__ == "__main__":
    main()
