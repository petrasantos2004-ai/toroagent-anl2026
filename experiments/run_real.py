"""
run_templates.py

this plays SBDANL and our changed version of it (SBDANLPatient) against the template agents
on random scenarios. every scenario gets played from both sides, and each agent gets its turn
offering first. the scoring is the official ANL 2026 one.

run:

    uv run python experiments/sbdanl/run_templates.py
    uv run python experiments/sbdanl/run_templates.py --generate 5 --seed 0 --reps 3

same seeds to get the same random scenarios.

the template agents are the opponents from the skeleton's main.py (DEFAULT_COMPETITORS), so
BoulwareTBNegotiator, SimpleNegotiator, MAPNeg and BOANeg. 

every run gets its own folder inside results, named after the date and time:

    summary.txt      tables
    negotiations.csv one row per negotiation from our side (main one)
    offers.csv       every offer either side made, with both utilities
    paired.csv       SBDANL and SBDANLPatient next to each other in the same setting
    scenarios.csv    the scenarios with their issues, outcomes and reservation values
    config.json      everything needed to repeat the run
    negmas_we_go_first/, negmas_they_go_first/   the raw files NegMAS writes for the two runs


"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import attrs
import numpy as np
import pandas as pd

# this file lives in anl2026/experiments/sbdanl, repo is two folders up
HERE = Path(__file__).resolve().parent
ANL = HERE.parents[1]
AGENTS_FOLDER = ANL / "anl_agents_2026"
for folder in (ANL, HERE, AGENTS_FOLDER):
    while str(folder) in sys.path:
        sys.path.remove(str(folder))
    sys.path.insert(0, str(folder))
# for parallel runs the worker processes need these folders too, or they can't import the agents
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(ANL), str(HERE), str(AGENTS_FOLDER)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
)

import negmas
from negmas.helpers import get_class
from negmas.tournaments.neg.simple.cartesian import cartesian_tournament

from negmas.inout import Scenario
from negmas.preferences.generators import generate_multi_issue_ufuns


def generate_random_scenarios(n_scenarios=1, n_issues=(1, 4), n_values=(5, 10), rational_fraction=1.0):
    """this is a copy of generate_random_scenarios from the template's main.py. we copied it
    instead of importing it so this script still works even if mynegotiator.py breaks. same code
    and same seed means the same scenarios run_tournament.py made with its generate option."""
    scenarios = []
    for _ in range(n_scenarios):
        ufuns = generate_multi_issue_ufuns(
            n_issues=random.randint(*n_issues), n_values=n_values,
            ufun_names=("First", "Second"), rational_fractions=[rational_fraction, rational_fraction],
        )
        scenarios.append(Scenario(outcome_space=ufuns[0].outcome_space, ufuns=ufuns))
    return scenarios

OUR_AGENTS = {
    "SBDANL": "team_22290.sbdanl.SBDANL",
    "SBDANLPatient": "sbdanl_patient.SBDANLPatient",
}
TEMPLATE_OPPONENTS = [
    "negmas.sao.BoulwareTBNegotiator",
    "examples.simple.SimpleNegotiator",
    "examples.map.MAPNeg",
    "examples.boa.BOANeg",
]
LATE = 0.97  # late in the tables means after this point in time, it's where SBDANL starts its end game


# helpers
def negmas_version() -> str:
    try:
        from importlib.metadata import version
        return version("negmas")
    except Exception:
        return getattr(negmas, "__version__", "?")


def parse(value):
    """NegMAS saves tuples and lists as text in its csv files, so this turns them back into Python."""
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def is_deal(agreement) -> bool:
    if agreement is None:
        return False
    if isinstance(agreement, float) and math.isnan(agreement):
        return False
    return str(agreement) not in ("None", "nan", "")


def advantage(u, r, mx, mn):
    """the official ANL 2026 advantage, worked out exactly the way NegMAS does it."""
    if (isinstance(r, float) and (math.isnan(r) or (math.isinf(r) and r < 0))):
        return u - mn if not math.isnan(mn) else 0.0
    return (u - r) / (mx - r) if mx != r else 0.0


def their_accuracy(ours: float, share: float) -> float:
    """takes our accuracy and our concealing share and gives back the opponent's accuracy of us."""
    if share <= 0:
        return float("nan") if ours > 0 else 0.0
    return ours * (1 - share) / share


def read_trace(path: Path) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


# tables
def build_tables(scores: pd.DataFrame, details: pd.DataFrame, traces: Path, our_names: list[str]):
    """one row per negotiation from our agent's side, and one row per offer."""
    details = details.set_index("mechanism_name")
    trace_files = {f.name: f for f in traces.glob("*.csv")} if traces.exists() else {}
    rows, offer_rows = [], []
    for _, me in scores[scores["strategy"].isin(our_names)].iterrows():
        neg = details.loc[me["mechanism_name"]]
        my_id = str(me["negotiator_id"])
        my_pos = int(my_id.rsplit("@", 1)[-1])
        ids = list(parse(neg["negotiator_ids"]))
        partners = list(parse(neg["partners"]))
        opp_pos = 1 - my_pos
        opp_id, opponent = ids[opp_pos], partners[opp_pos]
        utils, maxs, mins = parse(neg["utilities"]), parse(neg["max_utils"]), parse(neg["min_utils"])
        rvs = parse(neg["reserved_values"])
        deal = is_deal(neg["agreement"])
        u, r, mx, mn = float(utils[my_pos]), float(rvs[my_pos]), float(maxs[my_pos]), float(mins[my_pos])
        adv = advantage(u, r, mx, mn)
        score = float(me["opp_anl2026"])
        ours = float(me["opp_kendall_optimality"])   # it's the raw number because we told NegMAS not to split it
        share = score - adv
        theirs = their_accuracy(ours, share)
        proposer = str(neg.get("current_proposer", ""))
        if deal:
            accepted_by = "them" if proposer == my_id else "us"
        else:
            accepted_by = ""
        scenario = str(me["scenario"])
        row = {
            "agent": me["strategy"], "opponent": opponent,
            "scenario": scenario.replace("-1", ""), "sides_swapped": scenario.endswith("-1"),
            "we_offered_first": my_pos == 0, "rep": int(neg.get("rep", 0)),
            "deal": deal, "accepted_by": accepted_by,
            "rounds": int(neg["step"]), "end_time": float(neg["relative_time"]),
            "late_deal": deal and float(neg["relative_time"]) > LATE,
            "timed_out": bool(neg["timedout"]), "error": bool(me["has_error"]),
            "our_utility": u, "our_reserved_value": r, "their_utility": float(utils[opp_pos]),
            "advantage": adv, "concealing": share, "score": score,
            "our_model_accuracy": ours, "their_model_accuracy": theirs,
            "pareto_optimality": me.get("pareto_optimality"), "nash_optimality": me.get("nash_optimality"),
            "agreement": str(neg["agreement"]) if deal else "",
            "seconds": float(neg["execution_time"]), "run_id": neg["run_id"],
            "error_details": me.get("error_details", "") if bool(me["has_error"]) else "",
        }
        # NegMAS ends every trace file name with the run id, and that's how we find ours
        path = next((p for name, p in trace_files.items() if name.endswith(f"_{neg['run_id']}.csv")), None)
        trace = read_trace(path)
        if trace is not None and my_id in trace.columns and opp_id in trace.columns:
            mine = trace[trace["negotiator"] == my_id]
            theirs_t = trace[trace["negotiator"] == opp_id]
            row.update({
                "our_offers": len(mine), "our_distinct_offers": mine["offer"].nunique(),
                "our_first_offer_utility": mine[my_id].iloc[0] if len(mine) else np.nan,
                "our_last_offer_utility": mine[my_id].iloc[-1] if len(mine) else np.nan,
                "their_best_offer_utility": theirs_t[my_id].max() if len(theirs_t) else np.nan,
                "their_best_offer_round": int(theirs_t.loc[theirs_t[my_id].idxmax(), "step"]) if len(theirs_t) else -1,
                "their_last_offer_utility": theirs_t[my_id].iloc[-1] if len(theirs_t) else np.nan,
            })
            # left on the table is how much better their best offer was than the deal we ended up with
            row["left_on_table"] = (row["their_best_offer_utility"] - u) if deal else np.nan
            for _, o in trace.iterrows():
                if pd.isna(o["offer"]):
                    continue
                offer_rows.append({
                    "run_id": neg["run_id"], "agent": me["strategy"], "opponent": opponent,
                    "scenario": row["scenario"], "sides_swapped": row["sides_swapped"],
                    "we_offered_first": row["we_offered_first"], "rep": row["rep"],
                    "round": int(o["step"]), "relative_time": float(o["relative_time"]),
                    "who": "us" if o["negotiator"] == my_id else "them", "offer": o["offer"],
                    "our_utility": float(o[my_id]), "their_utility": float(o[opp_id]),
                })
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(offer_rows)


def averages(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    how = {
        "negotiations": ("score", "size"), "score": ("score", "mean"),
        "advantage": ("advantage", "mean"), "concealing": ("concealing", "mean"),
        "our_model_acc": ("our_model_accuracy", "mean"), "their_model_acc": ("their_model_accuracy", "mean"),
        "deal_pct": ("deal", "mean"), "we_accepted_pct": ("accepted_by", lambda s: (s == "us").mean()),
        "late_deal_pct": ("late_deal", "mean"), "avg_rounds": ("rounds", "mean"),
        "left_on_table": ("left_on_table", "mean"), "errors": ("error", "sum"),
    }
    how = {k: v for k, v in how.items() if v[0] in table.columns}
    out = table.groupby(by).agg(**how)
    for c in ("deal_pct", "we_accepted_pct", "late_deal_pct"):
        if c in out:
            out[c] = (100 * out[c].astype(float)).round(0)
    return out.round(3)


def paired(table: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """same opponent, scenario, side and order, played once by agent a and once by agent b."""
    key = ["opponent", "scenario", "sides_swapped", "we_offered_first", "rep"]
    cols = ["score", "advantage", "concealing", "deal", "our_utility", "rounds", "accepted_by",
            "our_model_accuracy", "their_model_accuracy"]
    A = table[table.agent == a].set_index(key)[cols]
    B = table[table.agent == b].set_index(key)[cols]
    p = A.join(B, lsuffix=f"_{a}", rsuffix=f"_{b}", how="inner").reset_index()
    for c in ("score", "advantage", "concealing", "our_utility", "rounds"):
        p[f"{c}_change"] = p[f"{c}_{b}"] - p[f"{c}_{a}"]
    p["outcome_changed"] = (p["our_utility_change"].abs() > 1e-9) | (p["rounds_change"] != 0)
    return p


def change_summary(p: pd.DataFrame, by: str | None) -> pd.DataFrame:
    g = p.assign(all="all") if by is None else p
    by = "all" if by is None else by
    out = g.groupby(by).agg(
        n=("score_change", "size"), changed=("outcome_changed", "sum"),
        score_change=("score_change", "mean"),
        score_change_se=("score_change", lambda s: s.std(ddof=1) / math.sqrt(len(s)) if len(s) > 1 else float("nan")),
        advantage_change=("advantage_change", "mean"), concealing_change=("concealing_change", "mean"),
        better=("score_change", lambda s: (s > 1e-9).sum()), worse=("score_change", lambda s: (s < -1e-9).sum()),
    )
    return out.round(4)


HOW_TO_READ = """\
How to read the tables. Every number is an average over negotiations, seen from our agent's side.
  score            official ANL 2026 score = advantage + concealing
  advantage        (our utility - reservation) / (best possible - reservation); 0 without a deal
  concealing       our share of the 1 concealment point = ours / (ours + theirs)
  our_model_acc    how well our opponent model ranks the opponent's outcomes (Kendall, 0..1)
  their_model_acc  how well the opponent's model ranks ours (worked out from the share; the
                   NegMAS built-ins such as BoulwareTBNegotiator have no model, so this is 0)
  deal_pct         % of negotiations ending in a deal
  we_accepted_pct  % of negotiations where WE accepted the final offer (vs. them accepting ours)
  late_deal_pct    % of negotiations ending in a deal after relative time {late}
  left_on_table    in deals: their best offer to us minus the utility we got (above 0 = we
                   accepted less than they had already offered)
  changed          paired negotiations whose outcome differs between the two agents
  better / worse   paired negotiations where the second agent scored higher / lower
""".format(late=LATE)


# main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate", type=int, default=5, help="how many random scenarios (default 5)")
    ap.add_argument("--seed", type=int, default=0, help="same seed = same random scenarios")
    ap.add_argument("--rational-fraction", type=float, default=1.0,
                    help="share of outcomes better than walking away (sets the reservation values)")
    ap.add_argument("--reps", type=int, default=1, help="how many times to play every pairing")
    ap.add_argument("--steps", type=int, default=100, help="rounds per negotiation")
    ap.add_argument("--agent", action="append",
                    help="our agents as module.Class (repeatable). Default: SBDANL and SBDANLPatient")
    ap.add_argument("--opponent", action="append", help="opponents as module.Class (repeatable). Default: the template agents")
    ap.add_argument("--serial", action="store_true", help="one CPU core: slower, easier to debug")
    ap.add_argument("--name", default="", help="extra word in the results folder name")
    args = ap.parse_args()

    # seed both random number generators, the same way run_tournament.py does
    random.seed(args.seed)
    np.random.seed(args.seed)
    scenarios = []
    for p in sorted((ANL / "scenarios").iterdir()):
        if p.is_dir():
            s = Scenario.load(p)
            if s is not None:
                scenarios.append(attrs.evolve(s, outcome_space=attrs.evolve(s.outcome_space, name=p.name)))
    print("real scenarios:", [s.outcome_space.name for s in scenarios], [s.outcome_space.cardinality for s in scenarios])

    agents = {p.rsplit(".", 1)[-1]: p for p in args.agent} if args.agent else dict(OUR_AGENTS)
    opponents = args.opponent or TEMPLATE_OPPONENTS
    our_names = list(agents)
    opp_names = [p.rsplit(".", 1)[-1] for p in opponents]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ANL / "results" / ("sbdanl-templates-" + (args.name + "-" if args.name else "") + stamp)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(agents)} agents x {len(opponents)} opponents x {len(scenarios)} scenarios x {args.reps} rep(s) -> {out}")

    started = time.time()
    # our agents only play the opponents, never each other and the opponents never play each other.
    # NegMAS puts the competitor in the first seat, so we run it twice. in the first run our agents
    # offer first, in the second run the opponents do (our agents sit in the second seat there,
    # and we list them as competitors too so NegMAS still scores them)
    first = cartesian_tournament(
        scenarios=scenarios,
        competitors=[get_class(p) for p in agents.values()], competitor_names=our_names,
        opponents=[get_class(p) for p in opponents], opponent_names=opp_names,
        n_repetitions=args.reps, n_steps=args.steps,
        opponent_modeling_metrics=("anl2026",),            # official ANL 2026 score
        distribute_opponent_modeling_scores=False,         # keeps our raw model accuracy and doesn't touch the score
        final_score=("opp_anl2026", "mean"),
        path=out / "negmas_we_go_first", njobs=-1 if args.serial else 0,
        verbosity=0, storage_format="csv", save_scenario_figs=False, raise_exceptions=False,
    )
    second = cartesian_tournament(
        scenarios=scenarios,
        competitors=[get_class(p) for p in list(opponents) + list(agents.values())],
        competitor_names=opp_names + our_names,
        opponents=[get_class(p) for p in agents.values()], opponent_names=our_names,
        n_repetitions=args.reps, n_steps=args.steps,
        opponent_modeling_metrics=("anl2026",),
        distribute_opponent_modeling_scores=False,
        final_score=("opp_anl2026", "mean"),
        path=out / "negmas_they_go_first", njobs=-1 if args.serial else 0,
        verbosity=0, storage_format="csv", save_scenario_figs=False, raise_exceptions=False,
    )
    took = time.time() - started

    t1, o1 = build_tables(first.scores, first.details, out / "negmas_we_go_first" / "negotiations", our_names)
    t2, o2 = build_tables(second.scores, second.details, out / "negmas_they_go_first" / "negotiations", our_names)
    table, offers = pd.concat([t1, t2], ignore_index=True), pd.concat([o1, o2], ignore_index=True)
    # the second run also has our agents playing each other, so we drop those games
    table = table[table.opponent.isin(opp_names)].reset_index(drop=True)
    offers = offers[offers.opponent.isin(opp_names)].reset_index(drop=True)
    table.to_csv(out / "negotiations.csv", index=False)
    offers.to_csv(out / "offers.csv", index=False)

    scen_rows = []
    for s in scenarios:
        scen_rows.append({
            "scenario": s.outcome_space.name, "n_issues": len(s.outcome_space.issues),
            "n_outcomes": s.outcome_space.cardinality,
            "values_per_issue": [len(list(i.all)) for i in s.outcome_space.issues],
            "reserved_value_first": float(s.ufuns[0].reserved_value),
            "reserved_value_second": float(s.ufuns[1].reserved_value),
        })
    pd.DataFrame(scen_rows).to_csv(out / "scenarios.csv", index=False)

    report = [f"SBDANL vs template agents, {time.strftime('%Y-%m-%d %H:%M')}",
              f"agents: {', '.join(our_names)}  |  opponents: {', '.join(opp_names)}",
              f"{len(scenarios)} random scenarios (seed {args.seed}), both sides and both orders, {args.reps} rep(s), "
              f"{args.steps} rounds, {len(table)} negotiations of our agents vs. the templates, took {took:.0f}s", "", HOW_TO_READ]
    report += ["SCENARIOS", pd.DataFrame(scen_rows).to_string(index=False), ""]
    report += ["EACH AGENT, ALL NEGOTIATIONS", averages(table, ["agent"]).to_string(), ""]
    report += ["EACH AGENT AGAINST EACH OPPONENT", averages(table, ["agent", "opponent"]).to_string(), ""]
    report += ["EACH AGENT ON EACH SCENARIO", averages(table, ["agent", "scenario"]).to_string(), ""]
    report += ["WHO ACCEPTED, AND WHEN (deals only)",
               averages(table[table.deal], ["agent", "accepted_by", "late_deal"]).to_string(), ""]

    if len(our_names) >= 2:
        a, b = our_names[0], our_names[1]
        p = paired(table, a, b)
        p.to_csv(out / "paired.csv", index=False)
        report += [f"WHAT CHANGED: {b} minus {a}, same opponent / scenario / side / order / rep",
                   "(score_change_se is the standard error: a change smaller than about 2x it may be noise)",
                   change_summary(p, None).to_string(), "",
                   "by opponent", change_summary(p, "opponent").to_string(), "",
                   "by scenario", change_summary(p, "scenario").to_string(), ""]
        moved = p[p.outcome_changed].sort_values("score_change")
        cols = ["opponent", "scenario", "sides_swapped", "we_offered_first", "rep",
                f"our_utility_{a}", f"our_utility_{b}", f"rounds_{a}", f"rounds_{b}",
                f"accepted_by_{a}", f"accepted_by_{b}", "score_change"]
        report += [f"NEGOTIATIONS THAT CHANGED ({len(moved)}), biggest losses first",
                   moved[cols].round(3).to_string(index=False) if len(moved) else "(none)", ""]

    errors = table[table.error]
    if len(errors):
        report += [f"ERRORS ({len(errors)})", errors[["agent", "opponent", "scenario", "error_details"]].to_string(index=False)]

    (out / "summary.txt").write_text("\n".join(report) + "\n")
    (out / "config.json").write_text(json.dumps({
        "agents": agents, "opponents": opponents, "generate": args.generate, "seed": args.seed,
        "rational_fraction": args.rational_fraction, "reps": args.reps, "steps": args.steps,
        "negmas_version": negmas_version(), "python": sys.version.split()[0],
        "seconds": round(took, 1),
    }, indent=2))
    print("\n".join(report[:3]))
    print(f"\nTables written to {out}  (start with summary.txt)")
