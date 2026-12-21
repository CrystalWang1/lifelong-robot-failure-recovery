"""V0.6C: compare symbolic-cost, legacy CARP and empirical local grasp scoring."""
import argparse
import sys
from pathlib import Path
import iam_carp_v06a2 as collection
import iam_carp_v04 as v4
import iam_carp_v05 as v5
from carp_v06c_policy import GraspRanker, recover_measured

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--local-policy",choices=["rule","heuristic","ml"],required=True)
    p.add_argument("--empirical-model-dir",type=Path,default=HERE/"models_v06b")
    p.add_argument("--grasp-support",type=Path,default=HERE/"grasp_support_v06c.json")
    a,rest=p.parse_known_args()
    # Restrict this prototype to supported simulated fixed-mode experiments.
    def value(k,default=None):
        return rest[rest.index(k)+1] if k in rest else default
    if value("--backend") not in ("pybullet","stub"):
        p.error("V0.6C is simulation-only: use --backend pybullet or stub")
    if value("--mode","fixed")!="fixed" or value("--command")!="transfer3":
        p.error("V0.6C supports fixed transfer3 only")
    if value("--solver","waypoint")!="waypoint" or value("--collision-filter","on")!="on":
        p.error("V0.6C requires waypoint solver and enabled collision filter")
    if value("--local-explore","default")!="default" or float(value("--task-explore","0"))!=0:
        p.error("Disable exploration for comparisons")
    if value("--carp-test","none")!="none":
        p.error("Injected failures are not included in this empirical benchmark")
    if "--dataset" not in rest or "--scenario" not in rest:
        p.error("Supply --dataset and --scenario")
    out=Path(value("--dataset")).resolve(); out.mkdir(parents=True,exist_ok=True)
    # Preserve original v4.generate and all adapters/guards.
    if a.local_policy=="rule":
        # Pure symbolic shortest-cost policy; same closed loop and safe action set.
        v4.IAMPlanner.score=lambda self,s,skill:1.0
    elif a.local_policy=="ml":
        ranker=GraspRanker(a.empirical_model_dir,a.grasp_support)
        def recover(robot,planner,max_steps=10,max_plans=6,log=print):
            def audit(row):
                v5.append(out/"ml_decisions.jsonl",row)
                print("[CARP ML]",row,flush=True)
            # v06a2 installs the measured geometry function at runtime.
            return recover_measured(robot,planner,ranker,v5.geometry,audit,max_steps,max_plans,log)
        v4.recover=recover
    v5.append(out/"policy.jsonl",{"policy":a.local_policy,"model":"0.6B" if a.local_policy=="ml" else None})
    print("[V06C] local_policy="+a.local_policy,flush=True)
    sys.argv=[sys.argv[0],*rest]
    collection.main()

if __name__=="__main__": main()
