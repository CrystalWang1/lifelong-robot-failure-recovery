"""Expanded placement and authorized nominal blocker restoration, simulation only."""
import argparse, sys, json
import numpy as np
import iam_carp_v05c4d1 as d
c=d.c

def run():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--allow-relocate-cell1',action='store_true')
    a,rest=p.parse_known_args(); sys.argv=[sys.argv[0],*rest]
    c.offsets=lambda: d.candidates(np.zeros(3))
    def install(*args,**kwargs):
        c.install(*args,**kwargs)
        from mission.session import Session
        from mission.transfer import MobileTransfer,TransferError
        from mission.frames import quat_to_R
        from mission.arm_safety import box_T,obb_aabb
        old_pick=MobileTransfer.pick; old_reset=Session.reset
        old_occupied=c.occupied
        def occupied(ctrl,cid,center,R):
            hits=old_occupied(ctrl,cid,center,R)
            s=ctrl._carp_session
            lo,hi=obb_aabb(box_T(center,R),ctrl.filter.cell_half)
            x0,y0,x1,y1=s.model.table_aabb['B']
            if not (lo[0]>=x0 and lo[1]>=y0 and hi[0]<=x1 and hi[1]<=y1): hits.append('table_boundary')
            return hits
        # Apply table check only to execution-stage placement, not d.assess's blocker IDs.
        old_place=MobileTransfer.place
        def place(ctrl,cid,dest):
            c.occupied=occupied
            try: return old_place(ctrl,cid,dest)
            finally: c.occupied=old_occupied
        def reset(s):
            old_reset(s); s._carp_relocation_attempted=False
        def pick(ctrl,cid):
            s=ctrl._carp_session
            if cid!=3 or s.args.command!='transfer3' or s.args.mode!='fixed': return old_pick(ctrl,cid)
            assessment=d.assess(s,a.allow_relocate_cell1)
            print('[CARP TASK]',json.dumps(assessment),flush=True)
            if assessment['status']=='candidate_clear': return old_pick(ctrl,cid)
            plans=assessment['relocation_candidates']
            if not plans or s._carp_relocation_attempted or ctrl.held is not None or s.monitor.total:
                raise TransferError('planning','No authorized safe relocation candidate')
            s._carp_relocation_attempted=True
            def skill(name,fn):
                t=s.backend.t
                try:
                    result=fn()
                    if s.monitor.total: raise TransferError('planning','Collision reported during relocation')
                except Exception as e:
                    print('[CARP TASK ACTION]',json.dumps({'skill':name,'verified':False,'seconds':s.backend.t-t,'error':str(e)}),flush=True); raise
                print('[CARP TASK ACTION]',json.dumps({'skill':name,'verified':True,'seconds':s.backend.t-t}),flush=True)
                return result
            def nav(st):
                s.go(st)
                if s.base.docked_station!=st: raise TransferError('planning','Dock verification failed')
            def acquire():
                old_pick(ctrl,1)
                if ctrl.held!=1: raise TransferError('planning','Blocker not held')
            def restore():
                result=place(ctrl,1,np.asarray(plans[0]['target']))
                if ctrl.held is not None or not result['pass']: raise TransferError('planning','Blocker restoration failed')
            def verify():
                check=d.assess(s,False)
                if check['status']!='candidate_clear': raise TransferError('planning','Destination still blocked')
                print('[CARP TASK CLEARANCE]',json.dumps(check),flush=True)
            skill('NAVIGATE_B',lambda:nav('B'))
            skill('PICK_BLOCKER',acquire)
            skill('PLACE_BLOCKER',restore)
            skill('VERIFY_CLEARANCE',verify)
            skill('NAVIGATE_A',lambda:nav('A'))
            return old_pick(ctrl,cid)
        Session.reset=reset; MobileTransfer.pick=pick; MobileTransfer.place=place
    c.b.a.c3.c2.install=install
    c.b.a.c3.run()
if __name__=='__main__': run()
