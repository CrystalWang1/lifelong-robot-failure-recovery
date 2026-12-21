"""Conservative grasp-motion guard for the IAM waypoint simulator."""
import numpy as np
import iam_carp_v05c4a as a


def swept_hits(check, start, end, step=0.005):
    start,end=np.asarray(start),np.asarray(end)
    n=max(1,int(np.ceil(np.max(np.abs(end-start))/step)))
    for q in np.linspace(start,end,n+1):
        hits=check(q)
        if hits: return hits
    return []


def install(*args, **kwargs):
    from mission.transfer import MobileTransfer, TransferError
    old_pick,old_move,old_track=MobileTransfer.pick,MobileTransfer.move,MobileTransfer._track
    def pick(ctrl,cid):
        if ctrl.solver!='waypoint' or not ctrl.filter.enabled:
            raise TransferError('planning','V05C4B requires waypoint solver and enabled filter')
        ctrl._carp_guard_pick=True
        try: return old_pick(ctrl,cid)
        finally: ctrl._carp_guard_pick=False
    def move(ctrl,target,label,direct=False):
        if getattr(ctrl,'_carp_guard_pick',False) and label=='align gripper':
            start=ctrl.tcp(); target=np.asarray(target)
            if start[2]<target[2]-0.02:
                print('[CARP GRASP] vertical retreat before folding',flush=True)
                old_move(ctrl,[*start[:2],target[2]],'guarded vertical retreat')
        return old_move(ctrl,target,label,direct=direct)
    def track(ctrl,q_sol,point,R_target,budget):
        if not getattr(ctrl,'_carp_guard_pick',False):
            return old_track(ctrl,q_sol,point,R_target,budget)
        from mission.frames import rotvec_from_R
        vmax=ctrl.max_joint_speed*ctrl.backend.dt
        for _ in range(budget):
            actual=np.asarray(ctrl.backend.arm_q()).copy()
            nxt=ctrl.q_cmd+np.clip(q_sol-ctrl.q_cmd,-vmax,vmax)
            hits=swept_hits(ctrl._hits,actual,nxt)
            if hits:
                ctrl.q_cmd=actual.copy(); ctrl.backend.set_arm_target(actual)
                print(f'[CARP GRASP] PREVENTED joint ramp: {hits}',flush=True)
                ctrl.events.record('collision_filter',f'guarded joint ramp: {hits}',recovered=False)
                raise TransferError('collision',f'Guarded joint ramp rejected: {hits}')
            ctrl.q_cmd=nxt; ctrl.backend.set_arm_target(nxt); ctrl.backend.step()
            hits=ctrl._hits(ctrl.backend.arm_q())
            if hits:
                ctrl.q_cmd=np.asarray(ctrl.backend.arm_q()).copy(); ctrl.backend.set_arm_target(ctrl.q_cmd)
                print(f'[CARP GRASP] actual pose conflict: {hits}',flush=True)
                # Nonrecoverable: do not resume after an observed geometric conflict.
                raise TransferError('planning',f'Actual arm pose conflict: {hits}')
            T=ctrl.T_world_tcp()
            if np.linalg.norm(T[:3,3]-point)<0.004 and np.linalg.norm(rotvec_from_R(R_target@T[:3,:3].T))<0.08: break
    MobileTransfer.pick=pick; MobileTransfer.move=move; MobileTransfer._track=track
    a.install(*args,**kwargs)

if __name__=='__main__':
    a.c3.c2.install=install
    a.c3.run()
