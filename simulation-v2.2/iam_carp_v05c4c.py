"""Destination feasibility and payload-aware placement, fixed waypoint mode."""
import numpy as np
import iam_carp_v05c4b as b


def offsets():
    yield np.zeros(3)
    for radius in (.002,.004):
        for theta in np.arange(8)*np.pi/4:
            yield np.array([radius*np.cos(theta),radius*np.sin(theta),0.])


def occupied(ctrl,cid,center,R):
    from mission.arm_safety import box_T,obb_overlap
    T=box_T(center,R)
    return [other for other,(O,h) in ctrl.filter.cell_boxes(skip=cid).items()
            if obb_overlap(T,ctrl.filter.cell_half,O,h,margin=.002)]


def path_ok(ctrl,points,R):
    from mission.frames import inv_T,make_T
    q=np.asarray(ctrl.backend.arm_q()).copy(); start=ctrl.tcp().copy()
    inv=inv_T(ctrl.base.T_world_ur5())
    for end in points:
        n=max(1,int(np.ceil(np.linalg.norm(end-start)/ctrl.WAYPOINT_M)))
        for p in np.linspace(start,end,n+1)[1:]:
            res=ctrl.kin.ik_ex(inv@make_T(R,p),q)
            if not ctrl._acceptable(res): return False,'IK'
            hits=b.swept_hits(ctrl._hits,q,res.q)
            if hits: return False,str(hits)
            q=res.q
        start=end
    return True,''


def install(*args,**kwargs):
    b.install(*args,**kwargs)
    from mission.transfer import MobileTransfer,TransferError
    from mission.frames import quat_to_R
    from mission.session import Session
    old_pick=Session.pick; old_place=MobileTransfer.place
    def pick(s,cid):
        if cid==3 and s.args.mode=='fixed':
            R=quat_to_R(s.backend.cell_pose(cid)[1])
            # Advisory only: payload orientation can change during docking.
            blocked=occupied(s.ctrl,cid,s.model.dest3,R)
            print(f'[CARP DEST] before pickup nominal overlap={blocked} (advisory)',flush=True)
        return old_pick(s,cid)
    def place(ctrl,cid,destination):
        if ctrl._carp_session.args.mode!='fixed': return old_place(ctrl,cid,destination)
        if not ctrl.filter.enabled or ctrl.solver!='waypoint' or ctrl.held!=cid:
            raise TransferError('planning','Placement guard requires held payload and waypoint collision filter')
        dest=np.asarray(destination,dtype=float); R=ctrl.R_tool_world(); rel=ctrl._rel
        payload_R=R@rel[:3,:3]; start=ctrl.tcp().copy(); selected=None
        for delta in offsets():
            center=dest+delta
            blocked=occupied(ctrl,cid,center,payload_R)
            if blocked:
                print(f'[CARP DEST] offset_mm={delta*1000} occupied={blocked}',flush=True); continue
            target=center-R@rel[:3,3]
            for extra in (0.,.08):
                height=max(start[2],target[2]+ctrl.CLEAR_DZ)+extra
                points=[np.array([*start[:2],height]),np.array([*target[:2],height]),target]
                ok,why=path_ok(ctrl,points,R)
                print(f'[CARP DEST] offset_mm={delta*1000} extra={extra} safe={ok} {why}',flush=True)
                if ok: selected=(points,height,target); break
            if selected: break
        if selected is None: raise TransferError('planning','No feasible placement candidate within original tolerance; payload retained')
        points,height,target=selected
        ctrl._carp_guard_pick=True
        try:
            for p,label in zip(points,('raise tool','carry to destination','lower to destination')): ctrl.move(p,label)
            actual=np.asarray(ctrl.backend.cell_pose(cid)[0]); error=np.linalg.norm(actual-dest)*1000
            if error>ctrl.PASS_MM or ctrl._hits(ctrl.backend.arm_q()):
                raise TransferError('planning','Pre-release verification failed; payload retained')
            ctrl.release(); ctrl.move([*target[:2],height],'retreat'); ctrl.step(60)
        finally: ctrl._carp_guard_pick=False
        final=np.asarray(ctrl.backend.cell_pose(cid)[0]); error=float(np.linalg.norm(final-dest)*1000); passed=error<=ctrl.PASS_MM
        ctrl.believed[cid]=dest.copy()
        print(f'[Placement] Cell {cid}: {error:.2f} mm; {"PASS" if passed else "FAIL"} ({ctrl.PASS_MM:.0f} mm demo tolerance)',flush=True)
        result={'destination':dest,'final':final,'error_mm':error,'pass':passed}
        if not passed: raise TransferError('placement','Placement outside original tolerance',result)
        return result
    Session.pick=pick; MobileTransfer.place=place

if __name__=='__main__':
    b.a.c3.c2.install=install
    b.a.c3.run()
