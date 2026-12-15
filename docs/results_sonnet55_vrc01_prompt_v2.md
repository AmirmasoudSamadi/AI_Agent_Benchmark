# Sonnet 5.5, real VRC01 subset, prompt v2 structure condition

Run on 2026-12-15 on GitHub Actions. Structure features come from a homology
model. Same setup as the v1 note: 22 VRC01 mutations, budget 40, `claude-sonnet-5-5`,
seeds 0-19, max 15 turns, 95% normal CIs, k = 5. Cost $1.26. No raw trajectories committed.

Prompt v2 (structure condition only): the system prompt says the structure tool
exists and that buried residues often matter more (a hint to test, not an answer),
and the tool accepts `mutation_id: "all"`. The no-structure runs are the unchanged v1
no-structure runs from the other note.

| top-5 recovery | no structure (n = 20) | structure, v1 (n = 20) | structure, v2 (n = 20) |
|---|---|---|---|
| vs computed | 0.83 +/- 0.05 | 0.84 +/- 0.04 | 0.83 +/- 0.07 |
| vs experiment | 0.37 +/- 0.05 | 0.39 +/- 0.04 | 0.38 +/- 0.03 |

Paired differences, v2 minus no structure: -0.00 +/- 0.08 (computed) and +0.01 +/- 0.06
(experiment). Method ceiling vs experiment: 0.40. All 20 episodes submitted.

**The agent now used the tool, and it changed what it did.** All 20 v2 episodes
fetched the features (22 mutations each; in v1 only 1 of 20 did). The first 8
mutations it measured had mean burial 0.84, against 0.66 without structure (0.51
across all 22). It measured fewer distinct mutations (14 against 22).

**But it did not change the score.** With budget 40 on 22 candidates, the
no-structure agent can already look at every mutation, so ordering has little left
to add; the scripted agents also showed structure helping only at small budgets.
Not tested: budgets of about 10 to 20, where not every mutation can be screened.

**Cautions.** The burial hint in the prompt is mine, not a measured result (burial
vs computed ddG: rho +0.47, 95% CI -0.03 to +0.80, n = 22). Structure v2 is a different
condition from v1. Results are for one model and one budget.
