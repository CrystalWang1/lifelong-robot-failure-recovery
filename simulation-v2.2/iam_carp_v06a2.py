"""Empirical instrumentation; keeps V05D safety and frozen models intact."""
import sys, argparse, json, random
from pathlib import Path
import numpy as np
import iam_carp_v06a as base
import iam_carp_v05 as v5
import iam_carp_v04 as v4
import iam_carp_v05c4a as nav
import iam_carp_v05c4d1 as dest


def geometric(s,cid,target=None):
    from mission.arm_safety import obb_aabb, box_T
    from mission.frames import quat_to_R
    ctrl=s.ctrl; pos,quat=s.backend.cell_pose(cid); pos=np.asarray(pos); half=ctrl.filter.cell_half
    lo,hi=obb_aabb(box_T(pos,quat_to_R(quat)),half)
    gaps=[]; distances=[]
    for k,(T,h) in ctrl.filter.cell_boxes(skip=cid).items():
        l,u=obb_aabb(T,h); gaps.append(float(np.linalg.norm(np.maximum(np.maximum(l-hi,lo-u),0))))
        distances.append(float(np.linalg.norm(T[:3,3]-pos)))
    size=float(np.linalg.norm(2*half)); tcp=np.asarray(ctrl.tcp()); nominal=np.asarray(s.model.cell_start[cid]);
    return {'object_displacement_norm':float(np.linalg.norm(pos-nominal)/size), 'nearest_aabb_gap_norm':min(gaps)/size if gaps else None,'nearest_center_norm':min(distances)/size if distances else None,'tcp_grasp_distance_norm':float(np.linalg.norm(tcp-pos-[0,0,ctrl.GRASP_DZ])/size),'target_error_norm':None if target is None else float(np.linalg.norm(np.asarray(target)-pos)/size),'held':ctrl.held is not None}


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False); p.add_argument('--local-explore',choices=['default','high','higher'],default='default'); p.add_argument('--measure-perception',action='store_true'); a,rest=p.parse_known_args(); sys.argv=[sys.argv[0],*rest]
    root=Path(rest[rest.index('--dataset')+1]).resolve(); root.mkdir(parents=True,exist_ok=True)
    def log(name,row): v5.append(root/name,row)
    old_geo=v5.geometry
    def geo(robot): return {**old_geo(robot),**geometric(robot.session,robot.cid,robot.target)}
    v5.geometry=geo
    old_generate=v4.IAMPlanner.generate
    preferred={'high':'RETRY_GRASP_HIGH','higher':'RETRY_GRASP_HIGHER'}.get(a.local_explore)
    def generate(self,s,goal,skills):
        # Restrict only search, not execution or safety; fallback if no complete plan.
        plan=[]
        if preferred and any(k.name==preferred for k in skills):
            plan=old_generate(self,s,goal,[k for k in skills if k.name not in v4.VARIANTS or k.name==preferred])
        if not plan: plan=old_generate(self,s,goal,skills)
        log('local_choices.jsonl',{'requested':a.local_explore,'available':[k.name for k in skills],'selected':[k.name for k in plan]})
        return plan
    v4.IAMPlanner.generate=generate
    old_install=nav.original_install
    def install(*args,**kwargs):
        old_install(*args,**kwargs)
        from mission.session import Session
        old_init=Session.__init__; old_assess=dest.assess
        def assess(s,allow):
            result=old_assess(s,allow)
            if s.ctrl.held is None:
                log('mission_geometry.jsonl',{'allow':allow,'free_candidates':result['free_candidates'],'blocker':geometric(s,1),'target':geometric(s,3)})
            return result
        dest.assess=assess
        def init(s,*args,**kwargs):
            old_init(s,*args,**kwargs)
            if not a.measure_perception: return
            perception=s.ensure_perception(); locate=perception.locate
            def measured(cid):
                try: pos=locate(cid)
                except LookupError as exc:
                    log('perception_calls.jsonl',{'cell':cid,'success':False,'error':str(exc)}); raise
                truth=np.asarray(s.backend.cell_pose(cid)[0]); log('perception_calls.jsonl',{'cell':cid,'success':True,'error_m':float(np.linalg.norm(pos-truth))}); return pos
            perception.locate=measured
            s.ctrl.locator=measured
            # Measured world coordinates must not be transformed as taught coordinates.
            s.ctrl.target_map=lambda p:np.asarray(p,dtype=float)
        Session.__init__=init
    nav.original_install=install
    base.main()
if __name__=='__main__': main()
