"""Tests for the alignment logic in scripts/crystal_check.py.

The script is loaded by path because ``scripts/`` is not a package.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "crystal_check.py"
_spec = importlib.util.spec_from_file_location("crystal_check", SCRIPT)
crystal_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crystal_check)

SEQ = "QVQLVQSGGQMKKPGESMRISCRASGYEF"


def test_identical_sequences_map_one_to_one() -> None:
    """An identical sequence aligns uniquely with full identity."""
    mapping, identity, n_distinct = crystal_check.align_chains(SEQ, SEQ)
    assert n_distinct == 1
    assert identity == 1.0
    assert mapping == {i: i for i in range(len(SEQ))}


def test_a_chain_embedded_in_a_longer_one_is_offset_correctly() -> None:
    """The model chain is found inside a longer crystal chain, with the right offset."""
    crystal = "GGGGGGGGGG" + SEQ + "TTTTTTTTTT"
    mapping, identity, _ = crystal_check.align_chains(SEQ, crystal)
    assert identity == 1.0
    assert mapping[0] == 10 and mapping[len(SEQ) - 1] == 10 + len(SEQ) - 1


def test_a_repeated_target_is_reported_ambiguous() -> None:
    """Two equally good placements mean no mapping: the check must be skipped."""
    mapping, _identity, n_distinct = crystal_check.align_chains(SEQ, SEQ + "GGGGG" + SEQ)
    assert mapping is None
    assert n_distinct > 1
