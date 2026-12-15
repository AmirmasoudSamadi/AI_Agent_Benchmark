# Results

All numbers below come from at least 20 seeds with 95% confidence intervals
(normal approximation; Wilson for proportions). Any single run is labelled as such.
Every structure-derived result uses features from a **homology model**.

## 1. What was tested

An agent has a fixed budget of free-energy "trials" and a list of candidate
mutations to alanine. It decides which to calculate and at what precision (1 to 5
trials per call; 5 is a full-precision calculation), then submits a ranked list of
the mutations it believes weaken binding most. The top 5 are scored.

The data are an alanine scan with lambda-dynamics free energies (`ddg_computed`)
and lab measurements (`ddg_experimental`). Calculations are served from a replay
cache, so the benchmark costs almost nothing to run. The lab values are visible to
the evaluator only; `tests/test_leakage.py` enforces that no tool output can reach
them.

Two answer keys are used on the same ranking:

| Score | Answer key | Question | Best possible |
|---|---|---|---|
| vs computed | lambda dynamics values | Did the agent spend its budget well? | 1.00 |
| vs experiment | lab values | Did it find the truly worst mutations? | the method ceiling |

**The method ceiling.** A perfect agent that knew every computed value exactly
would submit the top 5 by computed value. Checked against the lab, only some of
those are truly in the lab's top 5. That fraction is the ceiling. It is a property
of the data, not of any agent. On the 22 VRC01 mutations it is **0.40**
(2 of 5); on all 58 mutations it is 0.20. An agent at 0.38 against experiment is
essentially at the maximum.

How good is the method itself? Computed vs experimental: RMSE 1.14 kcal/mol
(n = 58; 1.14 for the 22 VRC01 rows), Spearman rho +0.35 (58) and +0.37 (22).
Random guessing gives an expected 0.23 on the 22 mutations.

## 2. Structural features (homology model)

Two features per mutation, computed from coordinates only (never from an energy;
an AST test enforces it): `burial` (fraction of the residue's surface lost when the
antibody binds) and `n_contacts` (antigen residues within 4.5 A). 22 of 22 VRC01
mutations mapped onto the model. Only these 22 have a structure.

| Feature vs `ddg_computed` (n = 22) | Spearman rho | 95% bootstrap CI |
|---|---|---|
| burial | +0.47 | [-0.03, +0.80] |
| n_contacts | +0.34 | [-0.14, +0.76] |

Both intervals include zero. Crystal check against 3NGB: both chains align at 100%
identity, rho +0.98 (burial) and +0.93 (n_contacts). At 100% identity the model
reproduces its template, so this shows only that the model derives from 3NGB; it is
not independent validation.

## 3. Scripted agents (no model, zero cost)

Same screen-and-refine policy in both conditions; structure only changes the order
in which mutations are screened. n = 20 seeds, k = 5, difference = with minus
without structure.

**Real data, 22 VRC01 mutations** (ceiling 0.40):

| budget | vs experiment: no structure | with structure | difference | vs computed difference |
|---|---|---|---|---|
| 10 | 0.19 +/- 0.07 | 0.42 +/- 0.03 | +0.23 +/- 0.07 | +0.36 +/- 0.06 |
| 20 | 0.30 +/- 0.06 | 0.37 +/- 0.03 | +0.07 +/- 0.06 | +0.40 +/- 0.10 |
| 40 | 0.35 +/- 0.06 | 0.41 +/- 0.03 | +0.06 +/- 0.06 | +0.09 +/- 0.07 |
| 60 | 0.38 +/- 0.03 | 0.39 +/- 0.03 | +0.01 +/- 0.04 | +0.03 +/- 0.07 |
| 110 | 0.38 +/- 0.03 | 0.38 +/- 0.03 | +0.00 +/- 0.04 | -0.01 +/- 0.07 |

Budgets were fixed before any result was seen; 110 = 22 x 5 is full enumeration.
Structure helps only where the budget cannot cover every mutation.

**Synthetic data, 58 mutations** (ceiling 0.60). The synthetic structural columns
are informative *by construction*, so this tests the machinery, not real benefit.

| budget | vs experiment: no structure | with structure | difference |
|---|---|---|---|
| 20 | 0.20 +/- 0.08 | 0.66 +/- 0.05 | +0.46 +/- 0.10 |
| 40 | 0.38 +/- 0.07 | 0.66 +/- 0.05 | +0.28 +/- 0.10 |
| 80 | 0.55 +/- 0.06 | 0.58 +/- 0.06 | +0.03 +/- 0.09 |
| 150 | 0.59 +/- 0.04 | 0.57 +/- 0.05 | -0.02 +/- 0.06 |

## 4. Real model: Claude Sonnet 5.5

22 VRC01 mutations, budget 40, 20 episodes per condition (seeds 0-19), max 15
turns, run through `run_eval` on GitHub Actions.

| | No structure | Structure, prompt v1 | Structure, prompt v2 |
|---|---|---|---|
| Top-5 vs computed | 0.83 +/- 0.05 | 0.84 +/- 0.04 | 0.83 +/- 0.07 |
| Top-5 vs experiment (ceiling 0.40) | 0.37 +/- 0.05 | 0.39 +/- 0.04 | 0.38 +/- 0.03 |
| Episodes that submitted a ranking | 20 / 20 | 20 / 20 | 20 / 20 |
| Episodes that used the structure tool | - | 1 / 20 | 20 / 20 |
| Mean trials spent (of 40) | 40.0 | 39.9 | 39.9 |
| 1-trial / 5-trial calls per episode | 22.0 / 2.0 | 22.1 / 2.1 | 13.5 / 4.4 |
| Cost per condition | $1.31 | $1.32 | $1.26 |

Paired differences (v2 minus no structure): -0.00 +/- 0.08 vs computed, +0.01 +/-
0.06 vs experiment. No condition differs from another.

**Prompt v1 vs v2.** In v1 the system prompt did not mention the structure tool, and
the agent called it in 1 of 20 episodes. v2 (structure condition only) states that
the tool exists, that buried residues often matter more (a hint to test, not an
answer), and the tool accepts `"all"` to return every candidate in one call. With v2
the agent used it every time and measured the more buried mutations first (mean
burial of the first 8 measured: 0.84, against 0.66 without structure; 0.51 over all
22). The scores did not change. The no-structure prompt is the same in all runs.

## 5. What this supports

- The agent loop runs end to end on a real model, and Sonnet 5.5 always submits a
  ranking and uses its whole budget.
- At budget 40 on 22 candidates the agent reaches the same score as scripted full
  enumeration (0.38, 110 trials) with about a third of the trials, **under the
  replay noise model below**.
- At this budget, structure makes no detectable difference, even when used.

## 6. What it does not support

- That structure does, or does not, help an agent in general. Budgets of about 10 to
  20, where not every mutation can be screened, were not run with a model; the
  scripted agents gain there.
- That the agent adds value over the method. It works from lambda-dynamics results
  and is capped by the method's agreement with the lab. The comparison to the
  method's RMSE is not like for like: RMSE measures predicted values, the agent's
  score measures a ranking decision.
- A ranking of agents. Against experiment every condition is at the ceiling.
- That the agent beats a simple rule: the scripted policy scored 0.79 vs computed
  (0.35 vs experiment) at budget 40 without structure.

## 7. Assumptions and limits

- **Replay noise model (assumed, not measured).** A cheaper call of n trials returns
  the true computed value plus Gaussian noise with standard error scaled by
  sqrt(5/n); `converged` is false below 3 trials. These are assumptions, and the
  cost-saving claim depends on them. They should be checked against real
  few-trial calculations.
- The real CSV has constant `converged`, `n_trials` and `exp_censored` columns, and
  `ddg_computed_sem` is a propagated uncertainty, not a 5-trial SEM.
- One model, one budget, one antibody. Haiku 5.5 refused the task on a smoke test and
  was not evaluated.
- Triage assigns one label per episode with a priority order, so a secondary cause
  can be hidden. All 60 model episodes were labelled `ok`, which means they
  submitted at least five ranked, measured mutations within budget, not that the
  choices were good.
- Homology model provenance ("MODELLER 10.6, template 3NGB") is stated by the author
  and is not verifiable from the PDB file, which has no REMARK lines.
- `burial` is computed against the antibody alone (gp120 and glycans removed): an
  interpretation of "burial".
- The burial hint in prompt v2 is the author's, not a measured result.
- Costs use `PRICES_USD_PER_MTOK` in `run_eval.py`; Haiku 5.5 cache prices are
  assumed (0.1x and 1.25x of input).
- The experiment answer key comes from a single lab data set; replicate error is not
  modelled.

## 8. Reproduce

```bash
# zero-cost rehearsal of the whole pipeline
python -m fe_agent_bench.run_eval --dataset real --structure on --budget 40 \
    --episodes 20 --out runs/rehearsal --dry-run

# scripted comparison (no key, no cost)
python scripts/compare_structure.py --dataset real

# real model, 20 seeds, hard-capped at $2 (needs ANTHROPIC_API_KEY)
python -m fe_agent_bench.run_eval --dataset real --structure on --budget 40 \
    --episodes 20 --model claude-sonnet-5-5 --out runs/real_b40_struct_v2
```

Run folders (`runs/`) and structure files (`structures/`) are git-ignored; no PDB
file, key or raw trajectory is committed. Checksums of the structure inputs and the
feature file are in `data/README.md`. Earlier per-condition notes:
`docs/results_sonnet55_vrc01_prompt_v1.md` and `docs/results_sonnet55_vrc01_prompt_v2.md`.
