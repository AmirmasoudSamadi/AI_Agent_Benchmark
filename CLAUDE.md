# fe-agent-bench

A benchmark measuring whether LLM agents make good decisions when driving expensive
free-energy calculations under a fixed budget.

## Non-negotiable rules
- `ddg_experimental` is ground truth for the EVALUATOR ONLY. It must never be reachable
  from any tool return value. `tests/test_leakage.py` enforces this; never weaken that test.
- Build the agent on the Claude Agent SDK. Do not add LangChain, LangGraph or any further
  orchestration layer on top of it.
- Every calculation tool returns value + uncertainty + convergence flag, never a bare number.
- Baselines are implemented and validated BEFORE the agent. Do not tune the agent against
  results the baselines have not been run on.
- All reported numbers come from >= 20 seeds with confidence intervals. No single runs.
- Never commit API keys, raw trajectories, or data from third-party or unpublished sources.

## Style
- Python 3.11+, type hints, numpy-style docstrings.
- Pure functions where possible; the environment holds the only mutable state.
- pytest for tests; every new module gets one.
