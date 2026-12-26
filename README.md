# ToroAgent, an automated negotiation agent for ANAC 2026

Team project for the ANAC Automated Negotiation League (ANL 2026), built on NegMAS. Agents in this league are scored on two things at once: how good a deal they get, and how well they hide their own preferences while modelling their opponent's.

Rather than writing an agent from scratch, we took SBDANL, one of the 2026 finalists, and changed one thing at a time, measuring each change on identical negotiations. Five changes held up. The result, ToroAgent, moves from 17th to 2nd of 17 finalists in our own round robin.

## The five changes

| | Change | Gain (main test) |
|---|---|---|
| C1 | Late in the negotiation, only accept offers within 0.02 of the best the opponent has made | +0.066 |
| C2 | Concede later (exponent 30) and start the late window at t = 0.99 | +0.102 |
| C3 | Weight early opponent offers more heavily in the opponent model | +0.008 |
| C4 | Scale the concession exponent with the number of rounds, e = min(N, 150) | +0.065 |
| C5 | Repeat our last bid while it still fits, and never bid below the opponent's best offer | +0.004 |

Each gain is measured against the version before it, over 720 paired negotiations. An exact copy of an agent playing itself shifts by at most 0.009, which is the noise floor. Together the changes take the score from 0.970 to 1.207, and from 0.806 to 1.071 against opponents we never tuned on.

## Round robin, all 17 finalists

| Rank | Before | Score | After | Score |
|---|---|---|---|---|
| 1 | Mirage | 1.132 | Mirage | 1.105 |
| 2 | Whale | 1.086 | **ToroAgent** | **1.090** |
| 3 | PerikosV3 | 1.068 | Whale | 1.063 |
| ... | | | | |
| 17 | SBDANL | 0.712 | BadIron | 0.741 |

ToroAgent has the best advantage score of the field (0.605). The 0.015 gap to Mirage is about one standard error, so the two are tied within the noise. At other round lengths ToroAgent places anywhere from 1st to 8th, so this is a good agent rather than a clearly best one.

`results/README.md` has the full numbers, the significance tests, and every idea we tested and dropped.

## Layout

| Folder | Contents |
|---|---|
| `agent/` | ToroAgent and the five intermediate versions, each a full copy of SBDANL with the changes stacked |
| `experiments/` | The tournament scripts and the variant classes used for screening |
| `results/` | Full results write-up, and the round-robin rankings before and after |
| `report/` | A short write-up of the five changes |

## What is not here

The raw per-negotiation logs come to about 8.8 GB, so they are left out. Re-running the scripts with the same seed reproduces them. The competition agents we played against belong to their own teams and are in the [official ANL repository](https://github.com/autoneg/anl-agents).

## Credit

ToroAgent is built on **SBDANL** by Hajime Endo (Team Ukku, Tokyo University of Agriculture and Technology), an ANL 2026 finalist. The five changes above, the experiments and the evaluation are ours.

Team project for CMPS 4150/6150 at Tulane University (Petra Dos Santos, Kory Rosen, Michael Weild). Petra's part was the opponent model.
