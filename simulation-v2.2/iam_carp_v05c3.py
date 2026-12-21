"""Scene-conditioned sampling, preserving the V05C2 controller."""
import argparse, sys, json
from pathlib import Path
from itertools import combinations
import numpy as np
import iam_carp_v05c2 as c2
from iam_carp_v05 import v4, main, append


def assess(model, offsets, clearance=0.002):
    from mission.arm_safety import box_T, obb_aabb, obb_overlap
    from mission.frames import rotz
    half=np.asarray(model.cell_size)/2
    boxes={}; outside=[]
    for cid, p in model.cell_start.items():
        dx,dy,yaw=offsets[cid]
        T=box_T(np.asarray(p)+[dx,dy,0],rotz(yaw)); boxes[cid]=T
        lo,hi=obb_aabb(T,half)
        x0,y0,x1,y1=model.table_aabb[model.cell_table0[cid]]
        if lo[0]<x0 or lo[1]<y0 or hi[0]>x1 or hi[1]>y1: outside.append(cid)
    pairs=[(a,b) for a,b in combinations(boxes,2) if obb_overlap(boxes[a],half,boxes[b],half,margin=clearance)]
    return boxes, outside, pairs


def choose(model, draw, policy, limit=500):
    for n in range(1,limit+1):
        offsets=draw(); boxes,outside,pairs=assess(model,offsets)
        # overlap cohort requires actual overlap by the existing controller tolerance, not just a small gap.
        if policy=='overlap':
            _,_,deep=assess(model,offsets,-0.004)
            accept=not outside and any(3 in pair for pair in deep)
        else: accept=policy=='legacy' or (not outside and not pairs)
        if accept: return offsets,boxes,outside,pairs,n
    raise RuntimeError(f'No {policy} scene found after {limit} draws; adjust noise range')


def run():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--scene-policy',choices=['valid','overlap','legacy'],default='valid')
    p.add_argument('--scene-max-draws',type=int,default=500)
    p.add_argument('--dataset',required=True); p.add_argument('--scenario',default='manual')
    args,rest=p.parse_known_args(); out=Path(args.dataset).resolve(); out.mkdir(parents=True,exist_ok=True)
    if args.scene_max_draws<1: p.error('scene-max-draws must be positive')
    def install(*a,**kw):
        from mission import session, perturb
        from mission.frames import R_to_quat
        original_trial=session.run_trial
        original_reset=session.Session.apply_part_misalignment
        def sample(s):
            xy,yaw=s.args.part_noise_xy,s.args.part_noise_yaw
            offsets,boxes,outside,pairs,n=choose(s.model,lambda:perturb.sample_part_offsets(s.model.cell_start,xy,yaw,s.part_rng),args.scene_policy,args.scene_max_draws)
            s.ctrl.believed={cid:np.array(pos,dtype=float) for cid,pos in s.model.cell_start.items()}
            for cid,T in boxes.items(): s.backend.set_cell_pose(cid,T[:3,3],R_to_quat(T[:3,:3]))
            _,_,deep=assess(s.model,offsets,-0.004)
            s._carp_scene={'policy':args.scene_policy,'draws':n,'outside':outside,'clearance_conflicts':pairs,'overlap_pairs':deep,'offsets':{str(k):list(v) for k,v in offsets.items()}}
            print('[CARP SCENE]',json.dumps(s._carp_scene),flush=True)
            return offsets
        def trial(s,i,command):
            result=original_trial(s,i,command)
            append(out/'scenes.jsonl',{'scenario':args.scenario,'seed':int(s.args.seed+i),'trial':i,**s._carp_scene,'metrics':result[0]})
            return result
        session.Session.apply_part_misalignment=sample
        session.run_trial=trial
        c2.install(*a,**kw)
    v4.install=install
    sys.argv=[sys.argv[0],'--dataset',str(out),'--scenario',args.scenario,*rest]
    main()

if __name__=='__main__': run()
