"""Sampled footprint safety for IAM docking; preserves existing manipulation recovery."""
import sys, json
import numpy as np
import iam_carp_v05c3 as c3


def path_samples(start, docked, nominal, lane, perturb):
    from mission.frames import compose_pose2d, wrap_angle
    p=np.array(start,dtype=float); target=compose_pose2d(nominal,perturb)
    yield p.copy()
    def rotate(yaw):
        nonlocal p
        d=wrap_angle(yaw-p[2]); n=max(1,int(np.ceil(abs(d)/0.01)))
        for _ in range(n):
            p[2]=wrap_angle(p[2]+d/n); yield p.copy()
    def straight(distance):
        nonlocal p
        n=max(1,int(np.ceil(abs(distance)/0.005)))
        for _ in range(n):
            p[:2]+=distance/n*np.array([np.cos(p[2]),np.sin(p[2])]); yield p.copy()
    if docked and abs(np.sin(p[2]))>0.2:
        yield from straight((lane-p[1])/np.sin(p[2]))
    dx,dy=target[0]-p[0],lane-p[1]; dist=np.hypot(dx,dy)
    if dist>=1e-4:
        yield from rotate(np.arctan2(dy,dx)); yield from straight(dist)
    yield from rotate(nominal[2]); yield from straight((target[1]-lane)/np.sin(nominal[2])); yield from rotate(target[2])


def conflicts(pose, tables, margin=0.005):
    from mission.layout import footprint_overlaps_aabb
    return [name for name,box in tables.items() if footprint_overlaps_aabb(pose,box,margin)]


def install(*a,**kw):
    from mission.session import Session
    from mission.motion import MobileBase
    from mission.transfer import TransferError
    old_init=Session.__init__; old_dock=MobileBase.dock; old_advance=MobileBase._advance
    def init(s,*args,**kwargs):
        old_init(s,*args,**kwargs); s.base._carp_tables=s.model.table_aabb
    def advance(b,ds=0.,dyaw=0.):
        if hasattr(b,'_carp_tables'):
            x,y,yaw=b.pose; p=(x+ds*np.cos(yaw),y+ds*np.sin(yaw),yaw+dyaw)
            hit=conflicts(p,b._carp_tables,0.0)
            if hit: raise TransferError('navigation',f'Runtime footprint guard: {hit}')
        return old_advance(b,ds,dyaw)
    def dock(b,name,nominal_pose,lane_y,perturbation=(0.,0.,0.)):
        requested=np.asarray(perturbation,dtype=float); selected=None
        for scale in (1.,.75,.5,.25,0.):
            candidate=requested*scale
            hit=next((h for p in path_samples(b.pose,b.docked_station,nominal_pose,lane_y,candidate) if (h:=conflicts(p,b._carp_tables))),[])
            print('[CARP DOCK]',json.dumps({'station':name,'requested':requested.tolist(),'candidate':candidate.tolist(),'scale':scale,'rejected':bool(hit),'obstacles':hit}),flush=True)
            if not hit: selected=candidate; break
        if selected is None: raise TransferError('navigation','No footprint-safe docking candidate')
        result=old_dock(b,name,nominal_pose,lane_y,selected)
        hit=conflicts(b.pose,b._carp_tables,0.)
        if hit: raise TransferError('navigation',f'Docking verification failed: {hit}')
        return result
    Session.__init__=init; MobileBase.dock=dock; MobileBase._advance=advance
    original_install(*a,**kw)

original_install=c3.c2.install
if __name__=='__main__':
    c3.c2.install=install; c3.run()
