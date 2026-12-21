"""Paired skill-collection entry point. Does not modify existing scripts/models."""
import argparse,sys
from pathlib import Path
import numpy as np
import iam_carp_v04 as v4
import iam_carp_v05 as v5
import iam_carp_v06a2 as v6
import iam_carp_v05c4c as placement
from carp_v07a_skills import make_adapter,legacy_score,install_orientation_scope,yaw_delta

def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--recovery-policy",choices=["legacy","burst","redock","yaw"],required=True)
    a,rest=p.parse_known_args()
    def value(k,default=None): return rest[rest.index(k)+1] if k in rest else default
    if value("--backend") not in ("pybullet","stub") or value("--command")!="transfer3" or value("--mode","fixed")!="fixed":
        p.error("V07A is for simulated fixed transfer3 only")
    if value("--solver","waypoint")!="waypoint" or value("--collision-filter","on")!="on": p.error("Enabled waypoint collision guards required")
    if value("--trials","1")!="1" or value("--carp-test","none")!="none" or value("--local-explore","default")!="default" or float(value("--task-explore","0"))!=0:
        p.error("Requires one trial, natural failure, no previous exploration")
    if not value("--dataset") or not value("--scenario"): p.error("Dataset and scenario required")
    root=Path(value("--dataset")).resolve(); root.mkdir(parents=True,exist_ok=True)
    def audit(r):
        v5.append(root/"interventions.jsonl",r)
        print("[V07A INTERVENTION]",r,flush=True)
    if a.recovery_policy!="legacy":
        v4.IAMAdapter=make_adapter(a.recovery_policy,audit)
        v4.IAMPlanner.score=legacy_score
    if a.recovery_policy=="yaw":
        old_install=placement.install
        def install(*args,**kwargs):
            old_install(*args,**kwargs)
            install_orientation_scope()
        placement.install=install
    # Enrich all arms' before-action observations, not post-action outcomes.
    old_geometry=v5.geometry
    def geometry(robot):
        from mission.frames import quat_to_R
        r=old_geometry(robot)
        try:
            R=quat_to_R(robot.backend.cell_pose(robot.cid)[1])
            r["cell_yaw_rad"]=float(np.arctan2(R[1,0],R[0,0]))
            r["grasp_yaw_error_rad"]=float(yaw_delta(robot.ctrl.R_tool_world(),R))
        except (ValueError,TypeError,IndexError):
            r["cell_yaw_rad"]=None; r["grasp_yaw_error_rad"]=None
        return r
    v5.geometry=geometry
    v5.append(root/"policy.jsonl",{"policy":a.recovery_policy,"version":"0.7A","yaw_source":"simulator_pose"})
    sys.argv=[sys.argv[0],*rest]
    v6.main()
if __name__=="__main__": main()
