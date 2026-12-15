# Sonnet 5.5, real VRC01 subset, prompt v1 (reported as is)

Run on 2026-12-15 through `run_eval` on GitHub Actions. No raw trajectories are
committed. Structure features come from a homology model.

**Setup.** 22 VRC01 mutations, budget 40 trials, `claude-sonnet-5-5`, 20 seeds per
condition (seeds 0-19, same seeds in both), max 15 turns, 95% normal CIs, k = 5.
Prompt v1: the original system prompt in both conditions; the structure condition
added the `get_structural_features` tool and nothing in the prompt about it.

| top-5 recovery | no structure (n = 20) | with structure (n = 20) | difference |
|---|---|---|---|
| vs computed values | 0.83 +/- 0.05 | 0.84 +/- 0.04 | +0.01 +/- 0.04 |
| vs experiment | 0.37 +/- 0.05 | 0.39 +/- 0.04 | +0.02 +/- 0.04 |

Method ceiling vs experiment for these 22 mutations, top-5: 0.40. All 40 episodes
submitted a ranking (triage `ok`: 40 of 40). Cost: $1.32 and $1.31 per condition
(about $0.066 per episode).

**The structure tool was almost never used.** In the 20 structure-on episodes it
was called in 1 (6 calls) and not in the other 19. The comparison therefore
measures "tool available but ignored", not whether structure helps an agent that
uses it. The prompt did not mention the tool, its description said the features
"are not free-energy estimates", and it took one mutation per call. The agent's
reasoning was not saved, so the reason is inferred from the prompt, not observed.

**Not claimed.** That structure does not help the agent. Scripted agents on the
same subset (not a model) gain only at budgets below 60; see the comparison script.

Prompt v2 (structure condition only) changes the prompt and the tool to encourage
use. It is a different condition from this one and is reported separately.
