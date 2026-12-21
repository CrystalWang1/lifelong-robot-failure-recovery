"""Simulation-only V09B: composable live skills, SPC scoring, executed registry search."""
import argparse,sys,json,math,hashlib
from pathlib import Path
from dataclasses import replace
from carp_v09a_registry import bind,CATALOG
from carp_v09b_planner import rank_plans,run_recovery
from carp_v08b_memory import StrategyMemory

def make_unified_adapter(models,intervention_audit,geometry):
    # V07D shares the existing guarded implementations of all three interventions.
    from carp_v07d_skills import make_adapter,LEGACY
    from carp import Skill,BY_NAME
    expanded=make_adapter("redock",intervention_audit)
    class Unified(expanded):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.used_interventions=set();self.initial_failure=None
        def available_skills(self):
            if not self.observe().safe or self.ctrl.held is not None:return []
            base=list(LEGACY.available_skills(self))
            # Each tested intervention has its own one-attempt episode budget.
            base=[a for a in base if not (a.name=="REDOCK_BASE" and (a.name in self.used_interventions or self.target is not None))]
            if self.cid==3:
                acquire=next((a for a in base if a.name=="REACQUIRE_OBJECT"),None)
                if acquire is not None and "REACQUIRE_BURST" not in self.used_interventions:
                    base.append(Skill("REACQUIRE_BURST",dict(acquire.pre),dict(acquire.effects),2.))
                if "RETRY_GRASP_YAW_ALIGNED" not in self.used_interventions and any(a.name in ("RETRY_GRASP","RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER") for a in base):
                    g=BY_NAME["RETRY_GRASP"]
                    base.append(Skill("RETRY_GRASP_YAW_ALIGNED",dict(g.pre),dict(g.effects),2.))
                if (not self.redocked and self.target is None and "REDOCK_BASE" not in self.used_interventions
                    and not any(a.name=="REDOCK_BASE" for a in base)):
                    base.append(Skill("REDOCK_BASE",{"viewpoint":False},{"viewpoint":True,"visible":False,"reachable":False,"trajectory":False},3.))
            bind(base) # fail closed; V09B intentionally permits sequential9 in all scenario families.
            return base
        def execute(self,a):
            # The inherited redock guard consults v07_attempted. Present the
            # per-action budget, not another intervention's history.
            if a.name in ("REACQUIRE_BURST","RETRY_GRASP_YAW_ALIGNED","REDOCK_BASE"):
                if a.name in self.used_interventions:raise RuntimeError("Intervention budget exhausted")
                self.used_interventions.add(a.name);self.v07_attempted=False
            return super().execute(a)
    Unified.v09_models=models
    Unified.v09_geometry=staticmethod(geometry)
    return Unified

class LocalExperience:
    """Uses V08B similarity machinery with NEW action identities and new scope.
    Both arms learn within a mission; only AEM opens/commits a persistent file.
    """
    def __init__(self,store,family,robot,observation):
        self.store=store;self.family=family;self.robot=robot;self.observation=observation
    def observe(self,s):
        return self.observation(s,self.robot.v09_geometry(self.robot),self.robot.initial_failure)
    def prepare(self,s,a):
        return {"family":self.family,"strategy":CATALOG[a.name].identity,
                "observation":self.observe(s),"t0":float(self.robot.backend.t)}
    def retain(self,r,ok):
        r={**r,"success":int(ok),"seconds":max(0.,float(self.robot.backend.t)-r["t0"])}
        del r["t0"]
        self.store.records=(self.store.records+[r])[-100:]

def make_scorer(robot,planner,experience,actual_state):
    import numpy as np
    from carp import BY_NAME,features
    obs=experience.observe(actual_state)
    def score(flags,skill,root):
        name=skill.name
        canonical=("RETRY_GRASP" if name.startswith("RETRY_GRASP") else
                   "REPOSITION_BASE" if name=="REDOCK_BASE" else
                   "REACQUIRE_OBJECT" if name=="REACQUIRE_BURST" else name)
        # Empirical model sees only measured root features, not imagined geometry.
        source="synthetic_prior";reason=None;p=None
        if root and robot.cid==3 and name!="REACQUIRE_BURST":
            row=dict(obs,action=name)
            try:
                ok,reason=robot.v09_models.support(row,"local")
                if ok:
                    q=float(robot.v09_models.local_estimate([row])[0])
                    if not math.isfinite(q) or not 0<=q<=1:raise ValueError("Invalid empirical probability")
                    p=q;source="empirical_local";reason=None
            except Exception as exc:reason=f"{type(exc).__name__}: {exc}"
        elif root:reason="Sequential9 untrained or cell outside empirical scope"
        else:reason="Hypothetical future state"
        if p is None:
            projected=replace(actual_state,**flags)
            p=float(planner.model.predict_proba(np.array([features(projected,BY_NAME[canonical])]))[0,1])
        if not math.isfinite(p) or not 0<=p<=1:raise ValueError("Invalid prior")
        # No current measured geometry is attached to projected states.
        est=experience.store.estimate(experience.family,skill.contract.identity,obs,p,0.) if root else {"p":p,"weight":0.}
        return {"p":est["p"],"prior_p":p,"source":source,"reason":reason,"measured_root":root,"memory_weight":est["weight"]}
    return score

def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--memory-file",type=Path,required=True);p.add_argument("--adaptive",action="store_true")
    a,rest=p.parse_known_args()
    def value(k):return rest[rest.index(k)+1]
    family=value("--scenario");root=Path(value("--dataset")).resolve();root.mkdir(parents=True,exist_ok=True)
    import iam_carp_v07c as c
    from carp_v07c_policy import observation
    here=Path(__file__).resolve().parent
    files=[here/n for n in ("iam_carp_v09b.py","carp_v09b_planner.py","carp_v09a_registry.py","carp_v07d_skills.py","carp.py","model.json")]
    files+=sorted((here/"models_v07b").glob("*.json"))
    scope={"version":"0.9B-action","family":family,"backend":value("--backend"),
           "hashes":{str(x.relative_to(here)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}}
    store=StrategyMemory(a.memory_file,scope,a.adaptive);before=len(store.records)
    def audit(row):
        with (root/"planner_v09b.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    def make(f,policy,models,decision_audit,local_audit,intervention_audit,geometry):
        return make_unified_adapter(models,intervention_audit,geometry)
    c.make_checkpoint_adapter=make
    # Cross-family yaw support needs the existing orientation restoration hook
    # on every mission, not just the original yaw family.
    if family!="yaw":
        original=c.placement.install
        def install(*args,**kwargs):
            original(*args,**kwargs);c.install_orientation_scope()
        c.placement.install=install
    def recover(robot,planner,max_steps=10,max_plans=6,log=print):
        exp=LocalExperience(store,family,robot,observation)
        def plan(s,bound):return rank_plans(s,bound,make_scorer(robot,planner,exp,s),max_depth=5,limit=5)
        def record(r):audit({"episode":robot.episode,"cell":robot.cid,**r})
        return run_recovery(robot,plan,exp,planner.memory,record,log,max_steps,max_plans)
    c.recover_checkpoint=recover
    sys.argv=[sys.argv[0],*rest];c.main()
    from pathlib import Path as P
    trials=P(root/"trials.jsonl")
    if not trials.exists() or len([x for x in trials.read_text(encoding="utf-8").splitlines() if x.strip()])!=1:
        raise RuntimeError("Incomplete mission; memory not committed")
    log_path=root/"planner_v09b.jsonl"
    if log_path.exists() and any(json.loads(l)["kind"]=="error" for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()):
        raise RuntimeError("Planner error; memory not committed, inspect planner_v09b.jsonl")
    if a.adaptive:store.retain([]) # already bounded in memory; atomic write only after trial completed
    print("[V09B MEMORY]",json.dumps({"before":before,"after":len(store.records),"persistent":a.adaptive}),flush=True)
if __name__=="__main__":main()
