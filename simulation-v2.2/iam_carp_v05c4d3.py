"""Expanded placement and authorized nominal blocker restoration, simulation only."""
import argparse, sys, json
from pathlib import Path
from task_search import search
import numpy as np
import iam_carp_v05c4d1 as d
c=d.c

def run():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--allow-relocate-cell1',action='store_true')
    p.add_argument("--task-risk-weight",type=float,default=3.)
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
            # Ask the existing geometry assessor for restoration feasibility even when
            # a small number of destination candidates remain free.
            plans=assessment['relocation_candidates']
            if a.allow_relocate_cell1 and assessment['blockers']==[1] and not plans:
                from mission.arm_safety import box_T,obb_aabb,obb_overlap
                target=np.asarray(s.model.cell_start[1]); R=quat_to_R(s.backend.cell_pose(1)[1]); half=ctrl.filter.cell_half
                lo,hi=obb_aabb(box_T(target,R),half); x0,y0,x1,y1=s.model.table_aabb['B']
                R3=quat_to_R(s.backend.cell_pose(3)[1])
                if lo[0]>=x0 and lo[1]>=y0 and hi[0]<=x1 and hi[1]<=y1 and not c.occupied(ctrl,1,target,R) and not obb_overlap(box_T(target,R),half,box_T(s.model.dest3,R3),half,margin=.002):
                    plans=[{'target':target.tolist()}]
            fraction=assessment['free_candidates']/max(1,assessment['evaluated'])
            choices=search(fraction,bool(plans) and not s._carp_relocation_attempted,risk_weight=a.task_risk_weight)
            record={'assessment':assessment,'candidates':choices,'selected':choices[0] if choices else None,'scoring':'heuristic','risk_weight':a.task_risk_weight}
            print('[CARP TASK SEARCH]',json.dumps(record),flush=True)
            def log(event):
                # Runner passes a unique dataset directory per process.
                if '--dataset' in sys.argv:
                    root=Path(sys.argv[sys.argv.index('--dataset')+1]); root.mkdir(parents=True,exist_ok=True)
                    with (root/'task_search.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(event)+'\n')
            log({'event':'decision',**record})
            if choices and choices[0]['strategy']=='adjust': return old_pick(ctrl,cid)
            if not choices: raise TransferError('planning','No symbolic task plan')
            if not plans or s._carp_relocation_attempted or ctrl.held is not None or s.monitor.total:
                raise TransferError('planning','No authorized safe relocation candidate')
            s._carp_relocation_attempted=True
            def skill(name,fn):
                t=s.backend.t
                try:
                    result=fn()
                    if s.monitor.total: raise TransferError('planning','Collision reported during relocation')
                except Exception as e:
                    log({'event':'action','skill':name,'verified':False,'seconds':s.backend.t-t,'error':str(e)})
                    print('[CARP TASK ACTION]',json.dumps({'skill':name,'verified':False,'seconds':s.backend.t-t,'error':str(e)}),flush=True); raise
                log({'event':'action','skill':name,'verified':True,'seconds':s.backend.t-t})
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
