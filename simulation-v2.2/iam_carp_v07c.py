"""Simulation-only checkpoint assessment and frozen strategy selection."""
import argparse,sys,math
from pathlib import Path
import numpy as np
import iam_carp_v04 as v4
import iam_carp_v05 as v5
import iam_carp_v06a2 as v6
import iam_carp_v05c4c as placement
from carp_v07a_skills import make_adapter,LEGACY,legacy_score,install_orientation_scope,yaw_delta
from carp_v07b_model import FrozenRecoveryModels
from carp_v07c_policy import FAMILIES,ALT,POLICIES,CHECKPOINT_ACTIONS,observation,decide,recover_checkpoint

HERE=Path(__file__).resolve().parent

def make_checkpoint_adapter(family,policy,models,audit,local_audit,intervention_audit,geometry):
    expanded=make_adapter(ALT[family],intervention_audit)
    class CheckpointAdapter(expanded):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.choice=None;self.choice_revision=0;self.initial_failure=None
        def available_skills(self):
            legacy=LEGACY.available_skills(self)
            if self.choice is not None:
                return super().available_skills() if self.choice else legacy
            s=self.observe()
            if self.cid!=3 or not s.safe or s.grasped or self.ctrl.held is not None:return legacy
            # V07B was trained at the actual first grasp-ready or pre-reacquisition checkpoint.
            if family=="yaw":
                if not (s.visible and s.reachable and s.trajectory):return legacy
            elif getattr(self,"step",0)!=0 or s.visible or s.trajectory or s.viewpoint:
                return legacy
            names=CHECKPOINT_ACTIONS[family]
            if not any(a.name==names[0] and a.feasible(s) for a in legacy):return legacy
            alternative=super().available_skills()
            feasible=any(a.name==names[1] and a.feasible(s) for a in alternative)
            g=geometry(self)
            obs=observation(s,g,self.initial_failure)
            row=decide(models,family,policy,obs,alternative_available=feasible)
            self.choice=row["selected_alternative"];self.choice_revision+=1
            audit({**row,"family":family,"episode":self.episode,"cell":self.cid,
                   "step_before":self.step,"arm_q":g.get("arm_q"),"sim_t":float(self.backend.t)})
            return alternative if self.choice else legacy
        def execute(self,a):
            # Advisory immediate-action scorer at the actual execution boundary.
            s=self.observe();g=geometry(self);row=dict(observation(s,g,self.initial_failure),action=a.name)
            rec={"episode":self.episode,"cell":self.cid,"step":self.step,"action":a.name,"status":"abstain"}
            try:
                ok,reason=models.support(row,"local") if self.cid==3 else (False,"Only cell 3 observed in V07B training")
                if ok:
                    p=float(models.local_estimate([row])[0])
                    if not math.isfinite(p) or not 0<=p<=1:raise ValueError("Invalid score")
                    rec.update(status="scored",predicted_verified=p)
                else:rec["reason"]=reason
            except Exception as exc:rec.update(status="error",reason=f"{type(exc).__name__}: {exc}")
            local_audit(rec)
            if self.choice:return super().execute(a)
            return LEGACY.execute(self,a)
    return CheckpointAdapter

def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--recovery-policy",choices=POLICIES,required=True)
    p.add_argument("--model-v07b-dir",type=Path,default=HERE/"models_v07b")
    a,rest=p.parse_known_args()
    def value(k,default=None):return rest[rest.index(k)+1] if k in rest else default
    if value("--backend") not in ("pybullet","stub") or value("--command")!="transfer3" or value("--mode","fixed")!="fixed":p.error("Simulation fixed transfer3 only")
    if value("--solver","waypoint")!="waypoint" or value("--collision-filter","on")!="on":p.error("Guarded waypoint solver required")
    if value("--trials","1")!="1" or value("--carp-test","none")!="none" or value("--local-explore","default")!="default" or float(value("--task-explore","0"))!=0:p.error("Single natural trial without exploration required")
    family=value("--scenario")
    if family not in FAMILIES or not value("--dataset"):p.error("Supported family and dataset required")
    root=Path(value("--dataset")).resolve();root.mkdir(parents=True,exist_ok=True)
    models=FrozenRecoveryModels(a.model_v07b_dir)
    if models.manifest.get("version")!="0.7B":p.error("Expected V07B frozen model bundle")
    def audit(name,row):
        v5.append(root/name,row)
        if name=="decisions_v07c.jsonl":print("[V07C DECISION]",row,flush=True)
    v4.IAMAdapter=make_checkpoint_adapter(family,a.recovery_policy,models,
        lambda r:audit("decisions_v07c.jsonl",r),lambda r:audit("local_scores_v07c.jsonl",r),
        lambda r:audit("interventions.jsonl",r),lambda r:v5.geometry(r))
    v4.IAMPlanner.score=legacy_score
    # v4.install invokes recover inside the original TransferError except block.
    # Capture original failure before any action; never use a later failure as input.
    def recover(robot,planner,max_steps=10,max_plans=6,log=print):
        exc=sys.exc_info()[1]
        robot.initial_failure=getattr(exc,"kind",None)
        result=recover_checkpoint(robot,planner,max_steps,max_plans,log)
        audit("episode_outcomes_v07c.jsonl",{"episode":robot.episode,"cell":robot.cid,
              "initial_failure":robot.initial_failure,"result":result,"steps":robot.step})
        return result
    v4.recover=recover
    if family=="yaw":
        install=placement.install
        def install_yaw(*args,**kwargs):
            install(*args,**kwargs);install_orientation_scope()
        placement.install=install_yaw
    old_geometry=v5.geometry
    def geo(robot):
        from mission.frames import quat_to_R
        r=old_geometry(robot)
        try:
            R=quat_to_R(robot.backend.cell_pose(robot.cid)[1])
            r["cell_yaw_rad"]=float(np.arctan2(R[1,0],R[0,0]))
            r["grasp_yaw_error_rad"]=float(yaw_delta(robot.ctrl.R_tool_world(),R))
        except (ValueError,TypeError,IndexError):r.update(cell_yaw_rad=None,grasp_yaw_error_rad=None)
        return r
    v5.geometry=geo
    v5.append(root/"policy.jsonl",{"policy":a.recovery_policy,"version":"0.7C","model":"0.7B","yaw_source":"simulator_pose","choice_set":family})
    sys.argv=[sys.argv[0],*rest]
    v6.main()
if __name__=="__main__":main()
