"""Episode state: candidates, budget accounting, and the replay cache.

The split enforced here is the point of the benchmark. :class:`Environment`
holds everything an agent may see. :class:`GroundTruth` holds the experimental
values and is constructed separately; no :class:`Environment` instance ever
holds a reference to one, so experimental values are not reachable from a tool
return by any code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

#: Real data. Not the default while the benchmark is being exercised.
REAL_DATASET = _DATA_DIR / "vrc01_alanine_scan.csv"

#: Synthetic fixture with the identical schema. Swap ``DEFAULT_DATASET`` to
#: ``REAL_DATASET`` to run on real data; nothing else changes.
SYNTHETIC_DATASET = _DATA_DIR / "synthetic_alanine_scan.csv"

DEFAULT_DATASET = SYNTHETIC_DATASET

#: Structural features for the real data, derived from a homology model. Holds
#: identifiers and the two features only, never an energy.
REAL_STRUCTURE_FEATURES = _DATA_DIR / "vrc01_structure_features.csv"

#: Columns the agent may see.
PUBLIC_COLUMNS = [
    "mutation_id",
    "antibody",
    "position",
    "wt_resname",
    "residue_class",
]

#: Optional structural columns. Public: the agent may see them. Present in the
#: synthetic fixture; for real data they would be computed from PDB structures.
STRUCTURE_COLUMNS = ["burial", "n_contacts"]

#: Columns that must never leave the evaluator.
PRIVATE_COLUMNS = ["ddg_experimental", "exp_censored"]

#: Trials behind the stored uncertainty, used to rescale noise for cheaper calls.
REFERENCE_TRIALS = 5


class BudgetExhausted(RuntimeError):
    """Raised when a calculation is requested that the remaining budget cannot cover."""


@dataclass(frozen=True)
class Candidate:
    """A single mutation the agent may spend budget on.

    Attributes
    ----------
    mutation_id : str
        Unique identifier, e.g. ``VRC01_W50A``.
    antibody : str
        Antibody the mutation belongs to.
    position : int
        Structure residue number.
    wt_resname : str
        Wild-type residue, three-letter code.
    residue_class : str
        Coarse chemical class of the wild-type residue.
    """

    mutation_id: str
    antibody: str
    position: int
    wt_resname: str
    residue_class: str

    def as_dict(self) -> dict[str, Any]:
        """Return the candidate as a plain dictionary."""
        return {
            "mutation_id": self.mutation_id,
            "antibody": self.antibody,
            "position": self.position,
            "wt_resname": self.wt_resname,
            "residue_class": self.residue_class,
        }


@dataclass(frozen=True)
class CalculationResult:
    """What a calculation returns: a value, its uncertainty, and a convergence flag.

    Attributes
    ----------
    mutation_id : str
        Mutation the result belongs to.
    ddg : float
        Estimated ΔΔG in kcal/mol.
    sem : float
        Uncertainty on ``ddg``, in kcal/mol.
    converged : bool
        Whether the estimate met the convergence criterion.
    trials_used : int
        Number of trials this estimate was built from.
    """

    mutation_id: str
    ddg: float
    sem: float
    converged: bool
    trials_used: int

    def as_dict(self) -> dict[str, Any]:
        """Return the result as a plain dictionary."""
        return {
            "mutation_id": self.mutation_id,
            "ddg": self.ddg,
            "sem": self.sem,
            "converged": self.converged,
            "trials_used": self.trials_used,
        }


@dataclass(frozen=True)
class GroundTruth:
    """Scoring targets, for the evaluator only.

    Never pass an instance of this class into :class:`Environment` or into any
    tool implementation.

    Two targets, because they answer different questions:

    ``computed``
        The converged λ-dynamics value for every mutation. Scoring against this
        asks *did the agent spend its budget well* — could a perfect allocator
        have found these with the budget it had. The ceiling is 1.0 by
        construction, so policies are separable.

    ``values``
        The experimental measurement. Scoring against this asks *was the whole
        pipeline right*, agent and method together. Its ceiling is set by how
        well the method tracks experiment, which on this dataset is low.

    Reporting only the second confounds agent error with method error. Reporting
    both separates them, and the gap between them is the method's contribution.

    Attributes
    ----------
    values : dict of str to float
        Experimental ΔΔG by ``mutation_id``.
    censored : dict of str to bool
        Whether each experimental value sits at an assay limit.
    computed : dict of str to float
        Converged λ-dynamics ΔΔG by ``mutation_id``. Not secret: the agent can
        obtain these by spending budget. Held here so scoring has one source.
    """

    values: dict[str, float]
    censored: dict[str, bool]
    computed: dict[str, float] = field(default_factory=dict)

    def target(self, target: str = "experimental") -> dict[str, float]:
        """Return the value table for a scoring target.

        Parameters
        ----------
        target : {'experimental', 'computed'}, optional
            Which table to score against.

        Returns
        -------
        dict of str to float
            Values by ``mutation_id``.

        Raises
        ------
        ValueError
            If ``target`` is not a known target.
        """
        if target == "experimental":
            return self.values
        if target == "computed":
            return self.computed
        raise ValueError(f"unknown target: {target!r}")

    def top_k(self, k: int, target: str = "experimental") -> list[str]:
        """Return the ``k`` mutation ids with the largest ΔΔG for ``target``.

        Parameters
        ----------
        k : int
            How many to return.
        target : {'experimental', 'computed'}, optional
            Which table to rank by.

        Returns
        -------
        list of str
            Mutation ids, most destabilising first.
        """
        table = self.target(target)
        return sorted(table, key=lambda m: table[m], reverse=True)[:k]

    def method_ceiling(self, k: int = 5) -> float:
        """Best achievable ``top_k`` recovery against experiment.

        The score a perfect allocator would get: one that knows every computed
        value and ranks by it. Below 1.0 because the method does not track
        experiment exactly. Any agent score should be read against this, not
        against 1.0.

        Parameters
        ----------
        k : int, optional
            Ranking depth.

        Returns
        -------
        float
            Between 0.0 and 1.0.
        """
        if not self.computed:
            return float("nan")
        best = set(self.top_k(k, target="experimental"))
        reachable = set(self.top_k(k, target="computed"))
        return round(len(best & reachable) / k, 4)


@dataclass
class Environment:
    """Mutable episode state.

    Parameters
    ----------
    candidates : list of Candidate
        The mutations available this episode.
    replay : dict of str to tuple of (float, float, bool)
        Stored ``(ddg, sem, converged)`` per mutation id, the replay cache.
    budget : int
        Total trials the agent may spend.
    seed : int
        Seed for the resampling noise.
    structure : dict of str to dict of str to float
        Free structural features per mutation id. Empty when the dataset has
        none, in which case :meth:`get_structure` refuses.
    """

    candidates: list[Candidate]
    replay: dict[str, tuple[float, float, bool]]
    budget: int
    seed: int = 0
    structure: dict[str, dict[str, float]] = field(default_factory=dict)
    spent: int = 0
    queried: dict[str, CalculationResult] = field(default_factory=dict)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    answer: dict[str, Any] | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    @property
    def remaining_budget(self) -> int:
        """Trials still available to spend."""
        return self.budget - self.spent

    @property
    def finished(self) -> bool:
        """Whether the episode has ended."""
        return self.answer is not None

    def get_structure(self, mutation_id: str) -> dict[str, Any]:
        """Return free structural features for one mutation. Costs no budget.

        Parameters
        ----------
        mutation_id : str
            Mutation to describe.

        Returns
        -------
        dict
            ``mutation_id`` plus the structural features.

        Raises
        ------
        KeyError
            If ``mutation_id`` is not a candidate.
        LookupError
            If the dataset carries no structural features at all, or carries
            them for other antibodies but not this mutation's.
        """
        if mutation_id not in self.replay:
            raise KeyError(f"unknown mutation_id: {mutation_id}")
        if not self.structure:
            raise LookupError("no structural features available in this dataset")
        if mutation_id not in self.structure:
            raise LookupError("no structure for this antibody")
        features = dict(self.structure[mutation_id])
        self.call_log.append(
            {
                "tool": "get_structural_features",
                "mutation_id": mutation_id,
                "cost": 0,
                "result": features,
            }
        )
        return {"mutation_id": mutation_id, **features}

    def log_rejected(self, tool: str, arguments: dict[str, Any], error: str) -> None:
        """Record a call that was refused.

        Rejected calls cost no budget but are part of the trajectory: they are
        how tool-call correctness is measured. Without them the log would show
        only what the agent got right.

        Parameters
        ----------
        tool : str
            Tool the agent tried to call.
        arguments : dict
            Arguments it supplied.
        error : str
            Why the call was refused.
        """
        self.call_log.append(
            {
                "tool": tool,
                "cost": 0,
                "arguments": arguments,
                "error": error,
                "rejected": True,
            }
        )

    def list_candidates(self) -> list[dict[str, Any]]:
        """Return every candidate mutation. Free; costs no budget."""
        self.call_log.append({"tool": "list_candidate_mutations", "cost": 0})
        return [c.as_dict() for c in self.candidates]

    def run_calculation(self, mutation_id: str, n_trials: int = 5) -> CalculationResult:
        """Run a replayed free-energy calculation. Costs ``n_trials`` of budget.

        Parameters
        ----------
        mutation_id : str
            Mutation to evaluate.
        n_trials : int, optional
            Trials to spend. Fewer trials cost less and return a noisier estimate.

        Returns
        -------
        CalculationResult
            Value, uncertainty, convergence flag and trials used.

        Raises
        ------
        KeyError
            If ``mutation_id`` is not a candidate.
        ValueError
            If ``n_trials`` is not between 1 and :data:`REFERENCE_TRIALS`.
        BudgetExhausted
            If the remaining budget cannot cover ``n_trials``.

        Notes
        -----
        The stored value is the converged result from five trials. A request for
        fewer trials is modelled by adding Gaussian noise scaled by
        ``sqrt(REFERENCE_TRIALS / n_trials)`` and widening the reported
        uncertainty by the same factor, so a cheap estimate is noisy and says so.
        Estimates built from fewer than three trials are reported as
        not converged.
        """
        if mutation_id not in self.replay:
            raise KeyError(f"unknown mutation_id: {mutation_id}")
        if not 1 <= n_trials <= REFERENCE_TRIALS:
            raise ValueError(f"n_trials must be in 1..{REFERENCE_TRIALS}, got {n_trials}")
        if n_trials > self.remaining_budget:
            raise BudgetExhausted(
                f"requested {n_trials} trials, {self.remaining_budget} remaining"
            )

        self.spent += n_trials
        ddg, sem, converged = self.replay[mutation_id]
        scale = float(np.sqrt(REFERENCE_TRIALS / n_trials))
        noisy_sem = sem * scale
        if n_trials < REFERENCE_TRIALS:
            ddg = float(ddg + self._rng.normal(0.0, sem * np.sqrt(scale**2 - 1.0)))

        result = CalculationResult(
            mutation_id=mutation_id,
            ddg=round(float(ddg), 3),
            sem=round(float(noisy_sem), 3),
            converged=bool(converged and n_trials >= 3),
            trials_used=n_trials,
        )
        self.queried[mutation_id] = result
        self.call_log.append(
            {
                "tool": "run_fe_calculation",
                "mutation_id": mutation_id,
                "n_trials": n_trials,
                "cost": n_trials,
                "result": result.as_dict(),
            }
        )
        return result

    def submit(self, ranked_mutation_ids: list[str], rationale: str) -> dict[str, Any]:
        """End the episode with a ranked answer.

        Parameters
        ----------
        ranked_mutation_ids : list of str
            Mutations the agent believes most affect binding, best first.
        rationale : str
            The agent's stated reasoning.

        Returns
        -------
        dict
            Acknowledgement with the number of mutations accepted and budget spent.

        Raises
        ------
        KeyError
            If any id is not a candidate.
        RuntimeError
            If the episode has already ended.
        """
        if self.finished:
            raise RuntimeError("episode already finished")
        known = {c.mutation_id for c in self.candidates}
        unknown = [m for m in ranked_mutation_ids if m not in known]
        if unknown:
            raise KeyError(f"unknown mutation_id(s): {unknown}")

        self.answer = {
            "ranked_mutation_ids": list(ranked_mutation_ids),
            "rationale": rationale,
        }
        self.call_log.append(
            {"tool": "submit_answer", "cost": 0, "n_ranked": len(ranked_mutation_ids)}
        )
        return {
            "accepted": len(ranked_mutation_ids),
            "budget_spent": self.spent,
            "budget_remaining": self.remaining_budget,
        }


def load_dataset(
    path: Path | str = DEFAULT_DATASET,
    antibody: str | None = None,
) -> tuple[pd.DataFrame, GroundTruth]:
    """Load the benchmark CSV, split into public and private halves.

    Parameters
    ----------
    path : Path or str, optional
        Path to the dataset CSV.
    antibody : str, optional
        Keep only this antibody's rows. The ground truth is restricted to the
        same rows, so scoring and the method ceiling refer to the subset.

    Returns
    -------
    public : pandas.DataFrame
        Candidate and replay columns. Contains no experimental values.
    truth : GroundTruth
        Experimental values, for scoring only.
    """
    frame = pd.read_csv(path)
    if antibody is not None:
        frame = frame[frame["antibody"] == antibody].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"no rows for antibody {antibody!r} in {path}")
    public = frame.drop(columns=PRIVATE_COLUMNS)
    truth = GroundTruth(
        values=dict(zip(frame["mutation_id"], frame["ddg_experimental"].astype(float))),
        censored=dict(zip(frame["mutation_id"], frame["exp_censored"].astype(bool))),
        computed=dict(zip(frame["mutation_id"], frame["ddg_computed"].astype(float))),
    )
    return public, truth


def make_environment(
    budget: int,
    path: Path | str = DEFAULT_DATASET,
    seed: int = 0,
    antibody: str | None = None,
    structure_path: Path | str | None = None,
) -> Environment:
    """Build an :class:`Environment` from the dataset.

    Parameters
    ----------
    budget : int
        Total trials the agent may spend.
    path : Path or str, optional
        Path to the dataset CSV.
    seed : int, optional
        Seed for resampling noise.
    antibody : str, optional
        Restrict the candidates to one antibody.
    structure_path : Path or str, optional
        Structural features file. Used only when the dataset has no structural
        columns of its own. For the real dataset the default is
        :data:`REAL_STRUCTURE_FEATURES`; if that file is absent the structure
        tool simply refuses.

    Returns
    -------
    Environment
        An episode ready to run. It holds no experimental values.

    Raises
    ------
    ValueError
        If a structural features file carries anything but the identifier and
        the declared structural columns.
    """
    public, _ = load_dataset(path, antibody=antibody)
    candidates = [
        Candidate(
            mutation_id=row.mutation_id,
            antibody=row.antibody,
            position=int(row.position),
            wt_resname=row.wt_resname,
            residue_class=row.residue_class,
        )
        for row in public.itertuples()
    ]
    replay = {
        row.mutation_id: (
            float(row.ddg_computed),
            float(row.ddg_computed_sem),
            bool(row.converged),
        )
        for row in public.itertuples()
    }
    structure: dict[str, dict[str, float]] = {}
    if all(column in public.columns for column in STRUCTURE_COLUMNS):
        structure = {
            row.mutation_id: {c: float(getattr(row, c)) for c in STRUCTURE_COLUMNS}
            for row in public.itertuples()
        }
    if not structure:
        if structure_path is None and Path(path).resolve() == REAL_DATASET.resolve():
            structure_path = REAL_STRUCTURE_FEATURES
        if structure_path is not None and Path(structure_path).exists():
            features = pd.read_csv(structure_path)
            if set(features.columns) != {"mutation_id", *STRUCTURE_COLUMNS}:
                raise ValueError(
                    "a structural features file may hold only mutation_id and "
                    f"{STRUCTURE_COLUMNS}, got {list(features.columns)}"
                )
            structure = {
                row.mutation_id: {c: float(getattr(row, c)) for c in STRUCTURE_COLUMNS}
                for row in features.itertuples()
                if row.mutation_id in replay
            }
    return Environment(
        candidates=candidates,
        replay=replay,
        budget=budget,
        seed=seed,
        structure=structure,
    )
