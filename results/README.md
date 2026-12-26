# Results of every change, C1 to C5

Every run uses the official ANL 2026 score (NegMAS 0.15.4). Agents in the same run play exactly the same negotiations, so their differences are paired. p values come from a Wilcoxon signed rank test over the scenario and opponent cells. Gains are means over 720 paired negotiations (660 against the new opponents).

## The versions

The code of every version is in `../versions`. Each file is a full copy of the original SBDANL (`anl_agents_2026/team_22290/sbdanl.py`) with the changes stacked on top, so `sbdanl_c3.py` has C1, C2 and C3.

| File | Class | What it adds |
|---|---|---|
| `sbdanl_c1.py` | `SBDANL_C1` | C1, stricter late acceptance. After t = 0.97 we only accept offers within 0.02 of the best one the opponent made, and anything above our reservation value only on the last step |
| `sbdanl_c2.py` | `SBDANL_C2` | C2, exponent 30 and late window 0.99 |
| `sbdanl_c3.py` | `SBDANL_C3` | C3, early offers count more in the opponent model (recency 2 to 10) |
| `sbdanl_c4.py` | `SBDANL_C4` | C4, exponent e = min(N, 150), with N the number of rounds |
| `sbdanl_c5.py` | `SBDANL_C5` | C5, repeat our last bid while it is still in the band, and never bid below the best offer the opponent made |
| `toroagent.py` | `ToroAgent` | the same as `SBDANL_C5` |

`versions_check` has the runs that check the files against the classes we tested with. With the same random seed, every file played exactly like the tested class in 62 or 63 of 64 negotiations, the same as a class against itself (63 of 64, some opponents use their own randomness).

## Gain of each change over the step before

Paper setup. Main test is seed 0 with 12 opponents (8 finalists and 4 templates), new scenarios is seed 1, new opponents is seed 0 with 11 unseen opponents. 100 rounds, 5 scenarios, both sides, both openers, 3 reps.

| Change | Main | New scenarios | New opponents | Folder |
|---|---|---|---|---|
| C1 | +0.066 (p < 0.001) | +0.051 (p < 0.001) | +0.010 (p = 0.15) | `c1_c2_final` |
| C2 | +0.102 (p < 0.001) | +0.114 (p < 0.001) | +0.180 (p < 0.001) | `c1_c2_final` |
| C3 | +0.008 (p = 0.03) | +0.004 (p = 0.02) | +0.003 (p = 0.09) | `c3_recency` (om-weighting seed 0 and 1, om-unseen seed 0) |
| C4 | +0.065 (p = 0.002) | +0.051 (p = 0.009) | +0.065 (p = 0.010) | `paper_setup_c3_to_c5` |
| C5 | +0.004 (p = 0.10) | +0.003 (p = 0.009) | +0.019 (p < 0.001) | `paper_setup_c3_to_c5` |
| Noise, exact copy | −0.001 to −0.004 | 0.000 to −0.001 | −0.002 to −0.009 | |
| Final (C5) over SBDANL | +0.237 | +0.224 | +0.265 | |

## Score after each change

| Agent | Main | New scenarios | New opponents |
|---|---|---|---|
| SBDANL | 0.970 | 0.974 | 0.806 |
| C1 | 1.036 | 1.025 | 0.817 |
| C2 | 1.138 | 1.139 | 0.997 |
| C3 | 1.138 | 1.144 | 0.987 |
| C4 | 1.203 | 1.195 | 1.052 |
| C5 | 1.207 | 1.198 | 1.071 |

The rows come from three different runs, so the paired gains above are the numbers to compare.

## Where the gain comes from, C3 to C5

| | Main | New scenarios | New opponents |
|---|---|---|---|
| Advantage | 0.619 to 0.689 | 0.631 to 0.684 | 0.500 to 0.569 |
| Concealing | 0.519 to 0.517 | 0.512 to 0.514 | 0.487 to 0.502 |
| Deals | 98.6% to 96.1% | 100% to 94.4% | 96.8% to 91.8% |
| Their model of us | 0.736 to 0.733 | 0.753 to 0.746 | 0.773 to 0.728 |

## First and final ranking

All 17 finalists on the same 6 scenarios, both sides, every pair twice, 100 rounds, 768 negotiations per agent. First ranking is `rankings/roundrobin-s7-n100-17-202719`. Final ranking, with SBDANL replaced by ToroAgent (C5), is `rankings/roundrobin-s7-n100-17-094835`.

| Rank | First ranking | Score | Final ranking | Score |
|---|---|---|---|---|
| 1 | Mirage | 1.132 | Mirage | 1.105 |
| 2 | Whale | 1.086 | ToroAgent | 1.090 |
| 3 | PerikosV3 | 1.068 | Whale | 1.063 |
| 4 | Snake | 1.037 | PerikosV3 | 1.062 |
| 5 | AaNanteLucky | 1.036 | BalanceOK | 1.019 |
| 6 | AgentNexus | 1.032 | AaNanteLucky | 1.017 |
| 7 | BalanceOK | 1.018 | Snake | 1.007 |
| 8 | BetterCallAgent | 1.009 | AgentNexus | 1.005 |
| 9 | Hallucinators | 0.993 | Ianos | 1.000 |
| 10 | Ianos | 0.983 | BetterCallAgent | 0.987 |
| 11 | StaBorn | 0.939 | Hallucinators | 0.976 |
| 12 | Anchor | 0.880 | StaBorn | 0.895 |
| 13 | Phantom8 | 0.867 | Anchor | 0.850 |
| 14 | AOA008 | 0.834 | Phantom8 | 0.823 |
| 15 | ChangAgent | 0.816 | ChangAgent | 0.806 |
| 16 | BadIron | 0.774 | AOA008 | 0.781 |
| 17 | SBDANL | 0.712 | BadIron | 0.741 |

ToroAgent has the highest advantage of all (0.605). The gap to Mirage is 0.015, about one standard error (0.012). Mirage is ahead on modelling the opponent (0.80 against 0.70).

The other `rankings` folders are round robins at other seeds and lengths, with C5 as `ToroAgent_new` (the name gives seed, rounds and number of agents).

| Rounds | Seed | ToroAgent rank | Winner |
|---|---|---|---|
| 30 | 11, 12 | 2, 2 | BetterCallAgent |
| 50 | 11, 12 | 8, 6 | BetterCallAgent |
| 100 | 7, 11, 12, 13 | 2, 2, 1, 5 | Mirage, Mirage, ToroAgent, AaNanteLucky |
| 200 | 11 | 4 | PerikosV3 |
| 300 | 11 | 1 | ToroAgent |

## Folders

| Folder | What is in it |
|---|---|
| `c1_c2_final` | C1 and C2 in the paper setup, the numbers in the paper |
| `c1_first_runs` | the first C1 runs |
| `c2_screen` | the overnight screen that chose C2 |
| `c3_recency` | how much early and late offers count, issue weights, Tunalı window model, Bayesian model, split by issue |
| `c4_c5_literature_screen` | the changes from the papers we cite (Faratin, HardHeaded, Baarslag, Williams, Tunalı, Hindriks, random search), the exponent screen and the 30 and 300 round check |
| `c4_exponent_rule` | e = c N sweep (ratio), fine sweep of c (fe), cap 100 to 300 (fc), a power rule (fp) |
| `paper_setup_c3_to_c5` | C3, C4 and C5 in the paper setup (the runs also have the dropped C6 as `UltBest` and its copy `C6Copy`) |
| `final_vs_sbdanl` | C5 against the original SBDANL and C2 at 30, 100 and 300 rounds |
| `rankings` | round robins of all finalists |
| `versions_check` | the files against the tested classes |
| `not_kept` | everything we tested and dropped |
| `other` | Ianos over 10 seeds and the October runs |

## Not kept

| Idea | Result | Folder |
|---|---|---|
| Opposed preferences prior (1 minus our utility) | +0.05 on generated scenarios, up to −0.09 on real ones | `not_kept/opponent_prior` |
| Prior with a tau check, and learning frozen at 0.8 | +0.05 on generated, about 0 on real | `not_kept/opponent_prior` |
| Freezing the model when the opponent starts conceding | about 0 | `not_kept/freeze_and_onset` |
| Exponent that adapts to the opponent | −0.03 to −0.11 | `not_kept/adaptive_exponent` |
| Late window counted in rounds | −0.07 to −0.33 | `not_kept/late_window_rounds` |
| Picking bids that hide our preferences | about 0 | `not_kept/hiding` |
| Sending their best offer back before the last step | about 0 | `not_kept/offer_back` |
| C6, sending their best offer back as first mover on the last step | +0.004 to +0.014 as tested, but only because of a bug (some opponents reuse the offer object, so the saved best offer turned into their latest one). Fixed, it loses −0.057 on real scenarios because opponents refuse an old offer at the deadline | `not_kept/last_offer` |

## What each run folder has

`config.json` the agents, opponents and settings. `scenarios.csv` the scenarios. `negotiations.csv` one row per negotiation. `paired.csv` the paired differences. `summary.txt` the tables per agent and per opponent. Round robin folders have `all_scores.csv`, `details.csv` and `ranking.csv`.

The offer logs (`offers.csv`) are 30 to 270 MB per run, 8.8 GB in total, so they are not here. Running the same script with the same seed makes them again.
