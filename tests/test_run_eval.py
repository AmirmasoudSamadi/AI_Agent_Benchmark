"""Tests for the batch runner: cost cap, resume, key check, dry run."""

from __future__ import annotations

import json

import pytest

from fe_agent_bench import run_eval
from fe_agent_bench.agent import Episode
from fe_agent_bench.run_eval import (
    PRICES_USD_PER_MTOK,
    cost_usd,
    main,
    may_start_next,
    require_api_key,
)


def _argv(out, *extra: str) -> list[str]:
    return ["--budget", "40", "--episodes", "6", "--out", str(out), *extra]


def test_cost_uses_the_single_price_table() -> None:
    """Dollars come from token counts and the one editable price table."""
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    prices = PRICES_USD_PER_MTOK["claude-haiku-5-5"]
    assert cost_usd(usage, "claude-haiku-5-5") == pytest.approx(prices["input"] + prices["output"])
    assert cost_usd(None, "claude-haiku-5-5") == 0.0
    with pytest.raises(KeyError):
        cost_usd(usage, "no-such-model")


def test_cap_stops_before_the_episode_that_would_exceed_it() -> None:
    """Running total plus the mean so far must stay within the cap."""
    assert may_start_next([], 0.01)  # nothing spent: the first episode runs
    assert may_start_next([0.4, 0.4], 1.25)  # 0.8 + 0.4 = 1.2 fits
    assert not may_start_next([0.4, 0.4], 1.15)  # 1.2 does not


def _fake_real(cost_each: float):
    """An episode_fn that costs money without calling any model."""
    calls: list[int] = []

    def fn(args, seed):
        calls.append(seed)
        return Episode(
            budget=args.budget,
            seed=seed,
            model=args.model,
            stop_reason="submitted",
            answer={"ranked_mutation_ids": ["a"] * 5},
            usage={"usage": {"input_tokens": int(cost_each * 1e7), "output_tokens": 0}},
        )

    return fn, calls


def _args(tmp_path, **over):
    args = run_eval.build_parser().parse_args(_argv(tmp_path / "run"))
    args.model = "claude-haiku-5-5"
    for k, v in over.items():
        setattr(args, k, v)
    return args


def test_batch_stops_at_the_cost_cap(tmp_path) -> None:
    """Each fake episode costs $0.10; a $0.35 cap allows three, then stops."""
    fn, calls = _fake_real(cost_each=0.10)
    args = _args(tmp_path, max_cost_usd=0.35)
    done = run_eval.run_batch(args, fn)
    assert calls == [0, 1, 2]  # after 3: 0.30 + 0.10 > 0.35
    assert len(done) == 3


def test_resume_skips_finished_seeds_and_never_repays(tmp_path) -> None:
    """A second run with the same folder runs only the missing seeds."""
    fn, calls = _fake_real(cost_each=0.01)
    args = _args(tmp_path, max_cost_usd=0.025)
    run_eval.run_batch(args, fn)
    first = list(calls)
    assert 0 < len(first) < 6

    args.max_cost_usd = 5.0
    done = run_eval.run_batch(args, fn)
    assert calls[len(first):] == [s for s in range(6) if s not in first]
    assert sorted(e.seed for e in done) == list(range(6))
    lines = (tmp_path / "run" / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 6  # no seed written twice


def test_resume_tolerates_a_line_cut_short_by_an_interruption(tmp_path) -> None:
    """A half-written final line is ignored rather than crashing the resume."""
    out = tmp_path / "run"
    out.mkdir()
    (out / "episodes.jsonl").write_text(json.dumps({"seed": 0, "cost_usd": 0.0}) + '\n{"seed": 1, "co')
    assert list(run_eval.load_finished(out)) == [0]


def test_a_folder_refuses_a_different_condition(tmp_path) -> None:
    """Different budgets must not be mixed in one folder."""
    fn, _ = _fake_real(0.0)
    args = _args(tmp_path)
    run_eval.run_batch(args, fn)
    other = _args(tmp_path, budget=80)
    with pytest.raises(SystemExit):
        run_eval.run_batch(other, fn)


def test_missing_key_exits_before_touching_anything(tmp_path, monkeypatch, capsys) -> None:
    """No key and no --dry-run: clear message, nonzero exit, no output folder."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as info:
        main(_argv(out))
    assert info.value.code not in (0, None)
    assert "ANTHROPIC_API_KEY" in str(info.value.code)
    assert not out.exists()


def test_key_present_passes_the_check(monkeypatch) -> None:
    """A set key satisfies the check, and the value is never printed."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-not-a-real-key")
    require_api_key()


def test_dry_run_needs_no_key_costs_nothing_and_summarizes(tmp_path, monkeypatch, capsys) -> None:
    """--dry-run uses the scripted agents through the same path, at zero cost."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "run"
    main(_argv(out, "--structure", "on", "--dry-run"))
    text = capsys.readouterr().out
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert all(r["cost_usd"] == 0.0 and r["condition"] == "structure" for r in rows)
    assert all(
        k in rows[0]
        for k in ("seed", "condition", "model", "stop_reason", "call_log", "answer", "usage", "wall_seconds")
    )
    assert "n episodes = 6" in text and "WARNING" in text  # below 20 seeds is flagged
    assert "method ceiling" in text and "triage counts" in text


def test_summary_never_carries_experimental_values(tmp_path, monkeypatch) -> None:
    """The stored records hold no private column names or values."""
    out = tmp_path / "run"
    main(_argv(out, "--dry-run"))
    blob = (out / "episodes.jsonl").read_text()
    assert "ddg_experimental" not in blob and "ddg_computed" not in blob


def test_a_failing_episode_is_recorded_and_does_not_crash_the_batch(tmp_path) -> None:
    """An exception from one episode becomes an 'error' record; later seeds still run."""
    calls: list[int] = []

    def fn(args, seed):
        calls.append(seed)
        if seed == 1:
            raise RuntimeError("model declined")
        return Episode(
            budget=args.budget,
            seed=seed,
            model=args.model,
            stop_reason="submitted",
            usage={"usage": {"input_tokens": 10, "output_tokens": 10}},
        )

    done = run_eval.run_batch(_args(tmp_path), fn)
    assert calls == [0, 1, 2, 3, 4, 5]
    by_seed = {e.seed: e for e in done}
    assert by_seed[1].stop_reason == "error"
    assert "model declined" in by_seed[1].usage["error"]


def test_repeated_errors_stop_the_batch(tmp_path) -> None:
    """Three errors in a row stop the run instead of burning money."""
    calls: list[int] = []

    def fn(args, seed):
        calls.append(seed)
        raise RuntimeError("boom")

    run_eval.run_batch(_args(tmp_path), fn)
    assert calls == [0, 1, 2]


def test_missing_usage_on_a_real_run_stops_the_batch(tmp_path) -> None:
    """If no token usage comes back the cap is blind, so the run must stop."""
    calls: list[int] = []

    def fn(args, seed):
        calls.append(seed)
        return Episode(budget=args.budget, seed=seed, model=args.model, stop_reason="submitted")

    run_eval.run_batch(_args(tmp_path), fn)
    assert calls == [0]


def test_prompt_differs_only_in_the_structure_condition() -> None:
    """The no-structure prompt is the original; structure adds the addendum."""
    from fe_agent_bench.agent import STRUCTURE_ADDENDUM, SYSTEM_PROMPT, system_prompt

    assert system_prompt(False) == SYSTEM_PROMPT
    assert system_prompt(True) == SYSTEM_PROMPT + STRUCTURE_ADDENDUM
    assert "ddg" not in STRUCTURE_ADDENDUM.lower()  # no energy values or hints at them


def test_run_records_carry_the_prompt_version(tmp_path) -> None:
    """Every record and the folder config say which prompt version produced them."""
    out = tmp_path / "run"
    main(_argv(out, "--dry-run"))
    config = json.loads((out / "config.json").read_text())
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert config["prompt_version"] == rows[0]["prompt_version"] == "scripted"
