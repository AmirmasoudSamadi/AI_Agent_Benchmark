"""Features must come from the structure only and never from an energy.

A structural feature that was computed from ``ddg_computed`` or
``ddg_experimental`` would make a with-structure comparison circular. These tests
fail if the feature code so much as names either column, if the builder opens the
energy dataset, or if a committed feature file carries anything but features.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FEATURE_CODE = [
    ROOT / "src" / "fe_agent_bench" / "structure.py",
    ROOT / "scripts" / "build_structure_features.py",
]

ENERGY_NAME = re.compile(r"ddg", re.IGNORECASE)


def _code_tokens(path: Path) -> list[str]:
    """Names, attributes, arguments and string literals in the code, minus docstrings.

    Prose in a docstring may say what the code must never do. What matters is
    whether the code itself can reach an energy, so docstrings are skipped.
    """
    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(
                getattr(body[0], "value", None), ast.Constant
            ):
                docstrings.add(id(body[0].value))

    tokens: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            tokens.append(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.append(node.attr)
        elif isinstance(node, ast.arg):
            tokens.append(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            tokens.append(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                tokens.append(node.value)
    return tokens


def test_feature_code_never_names_an_energy_column() -> None:
    """No name, argument or string in the feature code refers to an energy column."""
    for path in FEATURE_CODE:
        offenders = [t for t in _code_tokens(path) if ENERGY_NAME.search(t)]
        assert not offenders, f"{path.name} refers to an energy column: {offenders}"


def test_the_energy_check_can_actually_fail() -> None:
    """Guard the guard: a snippet that reads an energy column must be caught."""
    snippet = ROOT / "tests" / "_bad_feature_snippet.py"
    snippet.write_text("def f(table):\n    return table['ddg_computed']\n")
    try:
        assert [t for t in _code_tokens(snippet) if ENERGY_NAME.search(t)]
    finally:
        snippet.unlink()


def test_feature_code_does_not_load_tabular_data_of_energies() -> None:
    """The structure module loads no tables; the builder reads only the residue map."""
    structure_source = (ROOT / "src" / "fe_agent_bench" / "structure.py").read_text()
    assert "pandas" not in structure_source
    assert "read_csv" not in structure_source

    builder = (ROOT / "scripts" / "build_structure_features.py").read_text()
    assert "vrc01_alanine_scan" not in builder
    assert "synthetic_alanine_scan" not in builder
    assert builder.count("read_csv") == 1, "the builder may read exactly one table"


def test_residue_map_builder_reads_identity_columns_only() -> None:
    """The map builder restricts itself to identifying columns of the dataset."""
    source = (ROOT / "scripts" / "build_residue_map.py").read_text()
    assert "usecols=IDENTITY_COLUMNS" in source
    columns = re.search(r"IDENTITY_COLUMNS = \[(.*?)\]", source, re.S).group(1)
    assert not ENERGY_NAME.search(columns), columns


def test_committed_feature_file_holds_only_features() -> None:
    """The features CSV has exactly the identifier and the two features."""
    features = pd.read_csv(ROOT / "data" / "vrc01_structure_features.csv")
    assert list(features.columns) == ["mutation_id", "burial", "n_contacts"]
    assert len(features) == 22
    assert features["burial"].between(0.0, 1.0).all()


def test_committed_residue_map_holds_no_energy() -> None:
    """The residue map is identifiers and residue numbers only."""
    mapping = pd.read_csv(ROOT / "data" / "residue_map.csv")
    assert list(mapping.columns) == ["mutation_id", "chain", "resseq"]
