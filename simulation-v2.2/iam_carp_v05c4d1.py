"""Pre-mission destination assessment and authorized relocation planning (dry run)."""
import argparse, sys, json
import numpy as np
import iam_carp_v05c4c as c


def candidates(dest):
    yield np.asarray(dest).copy()
    for r in (.002,.004,.006,.008,.009):
        for a in np.arange(32)*2*np.pi/32:
            yield np.asarray(dest)+[r*np.cos(a),r*np.sin(a),0]


def assess(s, allow):
    from mission.frames import quat_to_R
    from mission.arm_safety import box_T, obb_aabb, obb_overlap
    ctrl=s.ctrl; dest=s.model.dest3; R=quat_to_R(s.backend.cell_pose(3)[1]); half=ctrl.filter.cell_half
    def fits(p,rot,table):
        lo,hi=obb_aabb(box_T(p,rot),half); x0,y0,x1,y1=s.model.table_aabb[table]
        return lo[0]>=x0 and lo[1]>=y0 and hi[0]<=x1 and hi[1]<=y1
    poses=[p for p in candidates(dest) if fits(p,R,'B')]
    blocked=[c.occupied(ctrl,3,p,R) for p in poses]
    free=[p.tolist() for p,h in zip(poses,blocked) if not h]
    blockers=sorted({int(k) for h in blocked for k in h})
    plans=[]
    if not free and blockers==[1] and allow:
        p=np.asarray(s.model.cell_start[1]); rot=quat_to_R(s.backend.cell_pose(1)[1])
        if fits(p,rot,'B') and not c.occupied(ctrl,1,p,rot) and not obb_overlap(box_T(p,rot),half,box_T(dest,R),half,margin=.002):
            plans.append({'strategy':'restore_nominal','blocker':1,'target':p.tolist(),'skills':['NAVIGATE_B','PICK_BLOCKER','PLACE_BLOCKER','VERIFY_CLEARANCE','RESUME_MISSION']})
    return {'free_candidates':len(free),'evaluated':len(poses),'blockers':blockers,'first_free':free[0] if free else None,'relocation_authorized':allow,'relocation_candidates':plans,'status':'candidate_clear' if free else 'relocation_candidate' if plans else 'no_sampled_solution'}


def run():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False); p.add_argument('--allow-relocate-cell1',action='store_true'); a,rest=p.parse_known_args(); sys.argv=[sys.argv[0],*rest]
    def install(*args,**kwargs):
        c.install(*args,**kwargs)
        from mission.session import Session
        from mission.transfer import TransferError
        old=Session.reset
        def reset(s):
            old(s)
            s._carp_destination=assess(s,a.allow_relocate_cell1)
            print('[CARP TASK]',json.dumps(s._carp_destination),flush=True)
        Session.reset=reset
        from mission.transfer import MobileTransfer
        pick=MobileTransfer.pick
        def guarded(ctrl,cid):
            s=ctrl._carp_session
            if cid==3 and getattr(s,'_carp_destination',{}).get('status') in ('relocation_candidate','no_sampled_solution'):
                raise TransferError('planning','Pre-pick destination assessment: no sampled clear pose; relocation execution not enabled')
            return pick(ctrl,cid)
        MobileTransfer.pick=guarded
    c.b.a.c3.c2.install=install
    c.b.a.c3.run()
if __name__=='__main__': run()
