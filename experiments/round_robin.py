import sys, random, time, os
from pathlib import Path
import numpy as np, pandas as pd, attrs
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_templates import generate_random_scenarios
from negmas.helpers import get_class
from negmas.tournaments.neg.simple.cartesian import cartesian_tournament

def main():
    seed = int(sys.argv[1]); n_scen = int(sys.argv[2]); steps = int(sys.argv[3]); reps = int(sys.argv[4])
    AG = {
     "Snake": "team_20829.snake_agent.Snake", "Ianos": "team_20963.anl2026.ianos.ianos.Ianos",
     "AaNanteLucky": "team_21329.aa_nante_lucky.AaNanteLucky", "Whale": "team_21350.whale.WhaleNegotiator",
     "ChangAgent": "team_21381.chang_agent.ChangAgent", "BadIron": "team_21565.badiron.Badiron",
     "AOA008": "team_21621.aoa.AOA008", "AgentNexus": "team_21639.agentnexus.AgentNexus",
     "Hallucinators": "team_21676.hallucinators.Hallucinators", "BalanceOK": "team_21688.balanceok.BalanceOKNegotiator",
     "BetterCallAgent": "team_21762.better_call_agent_infinity_v1000.BetterCallAgentInfinityV1000",
     "Anchor": "team_21786.anchor.AnchorNegotiator", "Phantom8": "team_21810.phantom8_negotiator.Phantom8Negotiator",
     "StaBorn": "team_22146.staborn_negotiator.StaBornNeg", "PerikosV3": "team_22271.perikos_v3.PerikosV3",
     "Mirage": "team_22289.mirage_v145.MirageV145", "SBDANL": "team_22290.sbdanl.SBDANL",
     "ToroAgent_C2": "om_variants.Final", "ToroAgent_new": os.environ.get("TORO", "lit_variants.Cap150"),
    }
    if len(sys.argv) > 5:
        drop = sys.argv[5].split(",")
        AG = {k: v for k, v in AG.items() if k not in drop}
    random.seed(seed); np.random.seed(seed)
    if os.environ.get("REAL"):
        from negmas.inout import Scenario
        scen = [attrs.evolve(Scenario.load(p), outcome_space=attrs.evolve(Scenario.load(p).outcome_space, name=p.name))
                for p in sorted(Path(os.environ.get("SCENARIOS", "scenarios")).iterdir()) if p.is_dir()]
    else:
        scen = [attrs.evolve(s, outcome_space=attrs.evolve(s.outcome_space, name=f"generated{k}"))
                for k, s in enumerate(generate_random_scenarios(n_scenarios=n_scen))]
    out = Path(f"{os.environ.get('RESULTS', 'results')}/roundrobin{os.environ.get('RRTAG','')}-s{seed}-n{steps}-{len(AG)}-{time.strftime('%H%M%S')}")
    t0 = time.time()
    r = cartesian_tournament(
        scenarios=scen, competitors=[get_class(p) for p in AG.values()], competitor_names=list(AG),
        n_repetitions=reps, n_steps=steps, self_play=False,
        opponent_modeling_metrics=("anl2026",), distribute_opponent_modeling_scores=False,
        final_score=("opp_anl2026", "mean"), path=out, njobs=0, verbosity=0,
        storage_format="csv", save_scenario_figs=False, raise_exceptions=False,
    )
    s = r.scores
    s.to_csv(out / "all_scores.csv", index=False)
    tab = s.groupby("strategy").agg(score=("opp_anl2026", "mean"), advantage=("advantage", "mean"),
                                     model_acc=("opp_kendall_optimality", "mean"), errors=("has_error", "mean"),
                                     n=("opp_anl2026", "size")).sort_values("score", ascending=False)
    tab.insert(0, "rank", range(1, len(tab) + 1))
    print(f"took {time.time()-t0:.0f}s -> {out}")
    print(tab.round(3).to_string())
    tab.to_csv(out / "ranking.csv")


if __name__ == "__main__":
    main()
