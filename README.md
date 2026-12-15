# AI Agent Benchmark

Python package: `fe_agent_bench`.

A small benchmark of whether LLM agents make good decisions when driving expensive
free-energy calculations under a fixed budget. Built on the Claude Agent SDK.

An agent receives a list of candidate alanine mutations and a budget of calculation
"trials". It chooses which mutations to calculate and at what precision (1 to 5 trials
per call), then submits a ranked list of the five it believes weaken binding most.
Calculations are served from a replay cache of precomputed lambda-dynamics results, so a
run costs almost nothing. Laboratory values are visible only to the evaluator;
`tests/test_leakage.py` enforces that no tool output can reach them.

## Headline result (one model, one budget, one antibody)

Claude Sonnet 5.5, 22 VRC01 alanine mutations, budget 40, 20 seeds per condition:

- The agent always submitted a ranking and used its whole budget.
- Its top-5 score against the computed values was 0.83 +/- 0.05, and against
  experiment 0.37 +/- 0.05, where the ceiling set by the method itself is 0.40.
- Giving the agent a free structure tool (features from a homology model) did not
  change the scores at this budget, even though the agent used the tool in every
  episode.

This is a null result at a budget where the agent can screen nearly every mutation.
The regime where structure should matter (budgets of about 10 to 20) has been run with
scripted agents only. Full tables, the method ceiling, and every assumption and
limitation are in [docs/RESULTS.md](docs/RESULTS.md). Please read section 7 before
citing any number.

## What this is not

- Not evidence that an agent beats the underlying free-energy method. The agent is
  capped by how well the computed values agree with experiment.
- Not a ranking of models. One model was evaluated.
- Not a validated noise model for few-trial calculations. The replay noise is an
  assumption (see docs/RESULTS.md, section 7).

## Quick start

```bash
pip install -e .
pytest
python -m fe_agent_bench.run_eval --help
python -m fe_agent_bench.run_eval --dataset synthetic --structure on --budget 40 \
    --episodes 20 --out runs/rehearsal --dry-run   # scripted agents, no API key
```

A real-model run needs `ANTHROPIC_API_KEY` in your environment (see `.env.example`;
never commit a key). Structure files are not distributed: place your own model at
`structures/vrc01_truncated.pdb` to reproduce the structure-derived features, or use
the committed feature table.

## Layout

- `src/fe_agent_bench/`: environment (replay cache, budget), SDK tools, agent,
  metrics, batch runner with a cost cap and resume
- `data/`: datasets and provenance (see `data/README.md`)
- `scripts/`: dataset construction, feature computation, scripted comparisons
- `docs/`: results and per-condition notes
- `CLAUDE.md`: contribution rules (no leakage, at least 20 seeds, no committed keys)
