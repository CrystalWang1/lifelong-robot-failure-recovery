"""V0.6C measured-state grasp ranking. Simulator-only; no motion commands."""
import hashlib
import json
import math
from pathlib import Path
from carp_v06b_model import FrozenModels, LOCAL_FIELDS

GRASPS = ("RETRY_GRASP", "RETRY_GRASP_HIGH", "RETRY_GRASP_HIGHER")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GraspRanker:
    def __init__(self, models_dir, support_path):
        self.support = json.loads(Path(support_path).read_text(encoding="utf-8"))
        self.model = FrozenModels(models_dir)
        if self.model.metadata["source_csv_sha256"]["local_actions.csv"] != self.support["source_csv_sha256"]:
            raise ValueError("Training dataset and grasp support manifest mismatch")
        if digest(Path(models_dir)/"local_success.json") != self.support["local_model_sha256"]:
            raise ValueError("Local model has changed; support manifest mismatch")
        if set(self.support["actions"]) != set(GRASPS):
            raise ValueError("Grasp support schema mismatch")

    def in_support(self, name, obs):
        ranges = self.support["actions"][name]["ranges"]
        for k in LOCAL_FIELDS:
            lo, hi = ranges[k]
            try:
                value = float(obs[k])
            except (KeyError, TypeError, ValueError):
                return False, f"missing {k}"
            if not math.isfinite(value):
                return False, f"nonfinite {k}"
            # Marginal-range check only, not a calibrated multi-dimensional OOD test.
            pad = (hi-lo)*self.support["padding_fraction"] + 1e-6
            if not lo-pad <= value <= hi+pad:
                return False, f"{name}:{k} out of training range"
        return True, ""

    def rank(self, current, candidates, observed):
        """Return unchanged selection on abstention. Only caller-validated candidates."""
        names = [a.name for a in candidates]
        record = {"before":current.name,"available":names,"selected":current.name,
                  "status":"abstain","candidates":[],"reason":""}
        if len(candidates)<2:
            record["reason"]="fewer than two feasible grasp variants"; return current,record
        if current.name not in names or len(set(names))!=len(names) or any(n not in GRASPS for n in names):
            record["reason"]="unsupported candidate set"; return current,record
        for name in names:
            ok,why=self.in_support(name,observed)
            if not ok:
                record["reason"]=why
                return current,record
        probabilities=self.model.local_probabilities([dict(observed,action=a.name) for a in candidates])
        if len(probabilities)!=len(candidates) or not all(math.isfinite(p) and 0<=p<=1 for p in probabilities):
            record["reason"]="invalid model estimates"; return current,record
        ranked=[]
        for a,p in zip(candidates,probabilities):
            # Same cost scale as IAMPlanner. Probabilities are empirical but uncalibrated.
            score=-math.log(max(.001,p))+.08*a.cost
            ranked.append((score,a.name,a,float(p)))
        ranked.sort(key=lambda x:(x[0],x[1]))
        record["candidates"]=[{"action":name,"p_success":p,"cost":float(score)} for score,name,_,p in ranked]
        best=ranked[0]
        current_cost=next(x[0] for x in ranked if x[1]==current.name)
        # Avoid unnecessary plan churn for effectively tied alternatives.
        choice=best[2] if current_cost-best[0]>0.02 else current
        record.update(selected=choice.name,status="scored",reason="cost improvement" if choice.name!=current.name else "keep existing plan")
        return choice,record


def measured_features(robot, s, geometry):
    """Use same before-action feature definition as the v0.6A2 exporter."""
    g=geometry(robot)
    row={k:g.get(k) for k in LOCAL_FIELDS if not k.startswith("state_")}
    row.update(state_reachable=bool(s.reachable),state_trajectory=bool(s.trajectory),state_visible=bool(s.visible))
    return row


def recover_measured(robot, planner, ranker, geometry, audit, max_steps=10,max_plans=6,log=print):
    """Original CARP loop + observed-state terminal-grasp re-ranking.

    The original plan search generates a symbolic multi-step sequence. At the
    grasp-ready checkpoint, only existing feasible one-step goal completions
    are re-ranked. No robot state transition or safety check is replaced.
    """
    plan=[]; plans=0; steps=0
    try:
        while True:
            s=robot.observe()
            if not s.safe: break
            if robot.goal(s): log("SUCCESS"); return "SUCCESS"
            if steps>=max_steps: break
            if not plan or not planner.valid(s,plan,robot.goal,robot.available_skills()):
                if plans>=max_plans: break
                plan=planner.generate(s,robot.goal,robot.available_skills()); plans+=1
                log(("PLAN" if plans==1 else "REPLAN")+": "+" -> ".join(a.name for a in plan))
                if not plan: break
            skills=robot.available_skills()
            # Only replace the terminal step in a real, safe, grasp-ready state.
            if len(plan)==1 and plan[0].name in GRASPS and s.visible and s.reachable and s.trajectory and not s.grasped:
                current=plan[0]
                candidates=[a for a in skills if a.name in GRASPS and a.feasible(s) and planner.valid(s,[a],robot.goal,skills)]
                try:
                    obs=measured_features(robot,s,geometry)
                    choice,record=ranker.rank(current,candidates,obs)
                    # Model and range failures must leave the validated plan intact.
                    # Disallow any manipulated return not present in feasible candidates.
                    if choice not in candidates:
                        choice=current; record.update(status="abstain",reason="candidate no longer valid",selected=current.name)
                except Exception as exc:
                    choice=current
                    record={"before":current.name,"selected":current.name,"available":[a.name for a in candidates],
                            "status":"abstain","reason":f"scoring error: {type(exc).__name__}","candidates":[]}
                if choice!=current:
                    if plans<max_plans:
                        plan=[choice]; plans+=1
                        log("REPLAN: "+choice.name+" (measured ML ranking)")
                    else:
                        record.update(selected=current.name,status="abstain",reason="plan budget exhausted")
                record.update(episode=getattr(robot,"episode",None),cell=robot.cid,step=steps+1)
                audit(record)
            # Original execution/verification, with an extra immediate validity check.
            a=plan[0]
            if not robot.observe().safe or not a.feasible(robot.observe()) or a not in robot.available_skills():
                break
            plan.pop(0); robot.execute(a); steps+=1; after=robot.observe()
            if not after.safe: break
            ok=robot.verify(s,a,after); planner.memory.retain(s,a,after,ok)
            log(f"EXECUTE {a.name}: verified={ok}")
            if robot.goal(after): log("SUCCESS"); return "SUCCESS"
            if ok and planner.valid(after,plan,robot.goal,robot.available_skills()): log("KEEP")
            else: plan=[]
    except Exception as exc:
        log(f"ERROR: {exc}")
    robot.safe_stop(); log("SAFE_STOP"); return "SAFE_STOP"
